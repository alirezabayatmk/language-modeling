# tiny_bert.py · Copyright (c) 2026 Alireza Bayat Makou · SPDX-License-Identifier: MIT
# License text: https://github.com/alirezabayatmk/language-modeling/blob/main/LICENSE-CODE · Simulation: https://alirezabayatmk.github.io/language-modeling/understanding-bert/
"""tiny_bert.py: a tiny BERT in one file, built like BERT (Devlin et al., 2018) and Hugging Face's BertModel.

WordPiece tokens; inputs [CLS] A [SEP] B [SEP] with segment embeddings; post-LN encoder layers with biases;
pretraining on two tasks at once, masked language modeling and next sentence prediction; then fine-tuning
with a classifier on the pooled [CLS] vector. Only the sizes are tiny.
Run: python tiny_bert.py   (CPU only; about a minute on a laptop)
"""
import copy
import math
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)            # one thread: the same numbers on every machine (sums in a fixed order)

# ===================================================== 0. settings
CORPUS = [
    "the capital of france is paris",
    "the capital of italy is rome",
    "the capital of spain is madrid",
    "the capital of japan is tokyo",
    "in france people speak french",
    "in italy people speak italian",
    "in spain people speak spanish",
    "in japan people speak japanese",
]
DOCS = [[CORPUS[i], CORPUS[i + 4]] for i in range(4)]   # 4 documents of 2 sentences: capital, then language
NUM_MERGES = 63                     # tokenizer: 5 specials + 27 symbols + 63 merges = 95
SPECIALS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]   # BERT's five special tokens
D, H, LAYERS, D_FF = 8, 2, 2, 32    # hidden size, heads, layers, intermediate size (4 × D, as in BERT)
MAXLEN, TYPES = 24, 2               # positions the model knows; segments A and B
STEPS, LR, WARMUP, SEED = 3000, 0.01, 30, 0  # BERT: 1M steps, 10,000 warm-up (1%), then linear decay
WD, BETAS, EPS, STD, DROP = 0.01, (0.9, 0.999), 1e-6, 0.02, 0.0   # BERT's Adam and init range; dropout:
# BERT uses 0.1; at width 8 that drops about one of a token's 8 numbers (tried: fill-in loss 0.49 instead of 0.17, NSP half wrong on NotNext)
P_PICK = 0.15                       # share of tokens the model must predict

# ===================================================== 1. tokenizer (WordPiece, as in BERT)
word_counts = Counter(w for s in CORPUS for w in s.split())
words = list(dict.fromkeys(w for s in CORPUS for w in s.split()))


def merge(symbols, a, b):
    """Replace every neighboring pair (a, b) by one symbol: a, then b without its ##."""
    out, i = [], 0
    while i < len(symbols):
        if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
            out.append(a + b[2:]); i += 2
        else:
            out.append(symbols[i]); i += 1
    return out


splits = {w: [w[0]] + ["##" + c for c in w[1:]] for w in words}   # ## = inside a word
base = sorted({t for s in splits.values() for t in s})
merges = []
while len(merges) < NUM_MERGES:
    counts, n = {}, Counter()       # pair counts, symbol counts
    for w in words:
        s = splits[w]
        for t in s:
            n[t] += word_counts[w]
        for p in zip(s, s[1:]):
            counts[p] = counts.get(p, 0) + word_counts[w]
    # WordPiece's score: pairs whose parts rarely occur apart win
    best = max(counts, key=lambda p: (counts[p] / (n[p[0]] * n[p[1]]), counts[p]))
    merges.append(best)
    splits = {w: merge(splits[w], *best) for w in words}
vocab = SPECIALS + base + [a + b[2:] for a, b in merges]
stoi = {t: i for i, t in enumerate(vocab)}
PAD, UNK, CLS, SEP, MASK = (stoi[t] for t in SPECIALS)


def tokenize_word(w):
    """Longest piece first, from the left (BERT's rule); a word that cannot be built becomes [UNK]."""
    if w in ("[mask]", "[MASK]"):
        return ["[MASK]"]           # one hidden token
    out, i = [], 0
    while i < len(w):
        j = len(w)
        while j > i and (w[i:j] if i == 0 else "##" + w[i:j]) not in stoi:
            j -= 1
        if j == i:
            return ["[UNK]"]
        out.append(w[i:j] if i == 0 else "##" + w[i:j])
        i = j
    return out


def tokens(sentence):
    return [stoi[t] for w in sentence.split() for t in tokenize_word(w)]


def encode(a, b=None):
    """[CLS] A [SEP] (B [SEP]): the token IDs and the segment IDs (0 for A, 1 for B)."""
    ids = [CLS] + tokens(a) + [SEP]
    seg = [0] * len(ids)
    if b is not None:
        tb = tokens(b) + [SEP]
        ids += tb
        seg += [1] * len(tb)
    return ids, seg


def pad(rows):
    """Fill every row up to the longest with [PAD] (ID 0; segment 0)."""
    L = max(len(r) for r in rows)
    return torch.tensor([r + [PAD] * (L - len(r)) for r in rows])


# ===================================================== 2. data: sentence pairs, hidden tokens
def make_pairs(gen, first=False):
    """One pretraining batch of 8 pairs, one per sentence as A (as BERT's create_pretraining_data.py does):
    a document's first sentence gets its real next sentence (IsNext) half the time, else a random sentence from
    another document (NotNext); a last sentence has no next one, so its B is always random (NotNext).
    Step 1 (first=True): our example, document 1 with its true next sentence."""
    A, B, nsp = [], [], []
    for d, doc in enumerate(DOCS):
        for i, a in enumerate(doc):
            other = [k for k in range(len(DOCS)) if k != d]
            k = other[int(torch.randint(len(other), (1,), generator=gen))]
            rand_b = DOCS[k][int(torch.randint(len(DOCS[k]), (1,), generator=gen))]
            real = i + 1 < len(doc) and (float(torch.rand(1, generator=gen)) < 0.5 or (first and d == 0))
            A.append(a); B.append(doc[i + 1] if real else rand_b); nsp.append(0 if real else 1)   # 0 = IsNext
    enc = [encode(a, b) for a, b in zip(A, B)]
    return pad([e[0] for e in enc]), pad([e[1] for e in enc]), torch.tensor(nsp)


def hide(ids, gen, first=False):
    """Pick 15% of the real tokens. A picked token becomes [MASK] (80%),
    a random token (10%) or stays (10%); only picked tokens are scored."""
    real = ids >= len(SPECIALS)
    picked = (torch.rand(ids.shape, generator=gen) < P_PICK) & real
    r = torch.rand(ids.shape, generator=gen)
    if first:                       # step 1: our example, france hidden (the random picks may hide more of it)
        picked[0, 4], r[0, 4] = True, 0.0
    targets = torch.where(picked, ids, torch.full_like(ids, -100))
    x = ids.clone()
    x[picked & (r < 0.8)] = MASK
    swap = picked & (r >= 0.8) & (r < 0.9)
    rand = torch.randint(len(SPECIALS), len(vocab), ids.shape, generator=gen)
    x[swap] = rand[swap]
    return x, targets


# ===================================================== 3. model (as Hugging Face's BertModel)
class BertEmbeddings(nn.Module):
    """Token + position + segment vectors, added, then LayerNorm and dropout."""
    def __init__(self):
        super().__init__()
        self.word_embeddings = nn.Embedding(len(vocab), D, padding_idx=PAD)
        self.position_embeddings = nn.Embedding(MAXLEN, D)
        self.token_type_embeddings = nn.Embedding(TYPES, D)
        self.LayerNorm = nn.LayerNorm(D, eps=1e-12)
        self.dropout = nn.Dropout(DROP)

    def forward(self, ids, seg):
        pos = torch.arange(ids.size(1))
        x = self.word_embeddings(ids) + self.position_embeddings(pos) + self.token_type_embeddings(seg)
        return self.dropout(self.LayerNorm(x))


class BertSelfAttention(nn.Module):
    """Q, K, V with biases; every token reads every token except [PAD]."""
    def __init__(self):
        super().__init__()
        self.query, self.key, self.value = nn.Linear(D, D), nn.Linear(D, D), nn.Linear(D, D)
        self.dropout = nn.Dropout(DROP)

    def forward(self, x, is_pad):
        B, T, _ = x.size()
        split = lambda t: t.view(B, T, H, D // H).transpose(1, 2)        # (B, H, T, d_k)
        q, k, v = split(self.query(x)), split(self.key(x)), split(self.value(x))
        att = (q @ k.transpose(-2, -1)) / math.sqrt(D // H)
        A = F.softmax(att.masked_fill(is_pad[:, None, None, :], float("-inf")), dim=-1)
        z = self.dropout(A) @ v
        return z.transpose(1, 2).reshape(B, T, D)


class BertLayer(nn.Module):
    """Post-LN, as BERT: x = LN(x + Attn(x)), then x = LN(x + FFN(x))."""
    def __init__(self):
        super().__init__()
        self.attention = BertSelfAttention()
        self.attention_output = nn.Linear(D, D)          # W_O
        self.attention_norm = nn.LayerNorm(D, eps=1e-12)
        self.intermediate = nn.Linear(D, D_FF)           # W_1
        self.output = nn.Linear(D_FF, D)                 # W_2
        self.output_norm = nn.LayerNorm(D, eps=1e-12)
        self.dropout = nn.Dropout(DROP)

    def forward(self, x, is_pad):
        a = self.dropout(self.attention_output(self.attention(x, is_pad)))
        u = self.attention_norm(x + a)                   # add, then LayerNorm
        m = self.dropout(self.output(F.gelu(self.intermediate(u))))
        return self.output_norm(u + m)


class BertModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = BertEmbeddings()
        self.layers = nn.ModuleList([BertLayer() for _ in range(LAYERS)])
        self.pooler = nn.Linear(D, D)                    # tanh(W [CLS]): the pooled output

    def forward(self, ids, seg):
        is_pad = ids == PAD
        x = self.embeddings(ids, seg)
        for layer in self.layers:
            x = layer(x, is_pad)
        return x, torch.tanh(self.pooler(x[:, 0]))       # every token's vector; the pooled [CLS]


class BertForPreTraining(nn.Module):
    """BERT plus its two pretraining heads: masked LM (on every token) and next sentence prediction (on [CLS])."""
    def __init__(self):
        super().__init__()
        self.bert = BertModel()
        self.transform = nn.Linear(D, D)                 # MLM head: dense, GELU, LayerNorm ...
        self.transform_norm = nn.LayerNorm(D, eps=1e-12)
        self.decoder_bias = nn.Parameter(torch.zeros(len(vocab)))   # ... then E^T (tied) plus a bias
        self.seq_relationship = nn.Linear(D, 2)          # NSP: IsNext or NotNext
        self.apply(init_weights)

    def forward(self, ids, seg, targets=None, nsp=None):
        h, pooled = self.bert(ids, seg)
        t = self.transform_norm(F.gelu(self.transform(h)))
        logits = t @ self.bert.embeddings.word_embeddings.weight.T + self.decoder_bias
        nsp_logits = self.seq_relationship(pooled)
        if targets is None:
            return logits, nsp_logits, None
        mlm = F.cross_entropy(logits.reshape(-1, len(vocab)), targets.reshape(-1), ignore_index=-100)
        loss = mlm + F.cross_entropy(nsp_logits, nsp) if nsp is not None else mlm
        return logits, nsp_logits, loss


def init_weights(m):
    """BERT's start: every weight from N(0, 0.02²), biases 0, LayerNorm γ = 1, β = 0."""
    if isinstance(m, (nn.Linear, nn.Embedding)):
        nn.init.normal_(m.weight, 0.0, STD)
    if isinstance(m, nn.Linear) and m.bias is not None:
        nn.init.zeros_(m.bias)


# ===================================================== 4. pretraining: masked LM + next sentence prediction
def make_optimizer(m, lr=LR):
    """Adam with decoupled weight decay 0.01, not on biases and LayerNorm (BERT's AdamWeightDecay)."""
    decay = [p for n, p in m.named_parameters() if p.dim() >= 2]
    nodecay = [p for n, p in m.named_parameters() if p.dim() < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": WD}, {"params": nodecay, "weight_decay": 0.0}],
                             lr=lr, betas=BETAS, eps=EPS)


def get_lr(it, steps=STEPS, lr=LR, warmup=WARMUP):
    """BERT's schedule: linear warm-up, then linear decay to 0."""
    if it < warmup:
        return lr * (it + 1) / warmup
    return lr * (steps - it) / (steps - warmup)


def train_step(m, opt, lr, *batch):
    for g in opt.param_groups:
        g["lr"] = lr
    loss = m(*batch)[-1]                    # forward: the model's loss (pretraining: MLM + NSP)
    opt.zero_grad(set_to_none=True)
    loss.backward()                         # backward: every gradient
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)   # as in BERT's code
    opt.step()                              # Adam update
    return loss.item()


def fill_loss(m):
    """The 4 documents as pairs ([CLS] A [SEP] B [SEP]); hide each real token once and score it: the mean MLM loss."""
    m.eval()
    xs, ss, ys = [], [], []
    for a, b in DOCS:
        ids, seg = encode(a, b)
        for t in range(len(ids)):
            if ids[t] >= len(SPECIALS):
                x = list(ids); x[t] = MASK
                y = [-100] * len(ids); y[t] = ids[t]
                xs.append(x); ss.append(seg); ys.append(y)
    with torch.no_grad():
        L = max(len(x) for x in xs)
        padr = lambda r, v: r + [v] * (L - len(r))
        loss = m(torch.tensor([padr(x, PAD) for x in xs]), torch.tensor([padr(s, 0) for s in ss]),
                 torch.tensor([padr(y, -100) for y in ys]))[-1]
    m.train()
    return loss.item()


def pretrain():
    torch.manual_seed(SEED)                 # a fixed random start
    model = BertForPreTraining()
    opt = make_optimizer(model)
    gen = torch.Generator().manual_seed(1)  # the same pairs and hidden tokens every run
    losses = [fill_loss(model)]
    for it in range(STEPS):
        ids, seg, nsp = make_pairs(gen, it == 0)
        x, y = hide(ids, gen, it == 0)      # 8 pairs, new hidden tokens
        train_step(model, opt, get_lr(it), x, seg, y, nsp)
        losses.append(fill_loss(model))
    model.eval()
    return model, losses


bert, losses = pretrain()
print(f"fill-in loss: start {losses[0]:.4f}, after {STEPS} steps {losses[-1]:.4f}")

# ===================================================== 5. using it: fill in the blank, is B the next sentence?
def fill(sentence, k=3, b=None):
    """The k most likely tokens for the [MASK] in sentence A or in a second sentence B."""
    ids, seg = encode(sentence, b)
    with torch.no_grad():
        logits = bert(torch.tensor([ids]), torch.tensor([seg]))[0]
    p = torch.softmax(logits[0, ids.index(MASK)], -1)
    top = p.topk(k)
    return [(vocab[i], round(float(q), 3)) for q, i in zip(top.values, top.indices)]


def is_next(a, b):
    """p(IsNext) for sentence B after sentence A."""
    ids, seg = encode(a, b)
    with torch.no_grad():
        nsp = bert(torch.tensor([ids]), torch.tensor([seg]))[1]
    return round(float(torch.softmax(nsp[0], -1)[0]), 3)


for a, b in [("the capital of [MASK] is paris", "in france people speak french"), ("the capital of france is paris", "in [MASK] people speak french"),
             ("the capital of [MASK] is paris", None)]:
    print(a, "|", b, "->", fill(a, b=b))
for a, b in [(CORPUS[0], CORPUS[4]), (CORPUS[0], CORPUS[7])]:
    print(f"IsNext? {a!r} + {b!r}: {is_next(a, b)}")

# ===================================================== 6. fine-tuning: true or false?
COUNTRIES = ["france", "italy", "spain", "japan"]
CITIES = ["paris", "rome", "madrid", "tokyo"]
LANGS = ["french", "italian", "spanish", "japanese"]
facts = [(f"the capital of {c} is {x}", int(i == j)) for i, c in enumerate(COUNTRIES) for j, x in enumerate(CITIES)]
facts += [(f"in {c} people speak {x}", int(i == j)) for i, c in enumerate(COUNTRIES) for j, x in enumerate(LANGS)]
HELD_OUT = ("the capital of italy", "in france people")   # 8 sentences, no label
train_set = [(s, y) for s, y in facts if not s.startswith(HELD_OUT)]
test_set = [(s, y) for s, y in facts if s.startswith(HELD_OUT)]


class BertForSequenceClassification(nn.Module):
    """BERT's fine-tuning model: the encoder, dropout, and one new layer on the pooled [CLS] vector."""
    def __init__(self, bert_model, n_classes=2):
        super().__init__()
        self.bert = bert_model
        self.dropout = nn.Dropout(DROP)
        self.classifier = nn.Linear(D, n_classes)
        init_weights(self.classifier)

    def forward(self, ids, seg, labels=None):
        _, pooled = self.bert(ids, seg)
        logits = self.classifier(self.dropout(pooled))
        if labels is None:
            return logits, None
        return logits, F.cross_entropy(logits, labels)


def batch_of(data):
    enc = [encode(s) for s, _ in data]
    return pad([e[0] for e in enc]), pad([e[1] for e in enc])


def finetune(bert_model, steps=300, lr=0.003):
    """Train all weights (encoder and classifier) on the 24 labeled sentences."""
    torch.manual_seed(SEED)
    clf = BertForSequenceClassification(bert_model)
    clf.train()
    opt = make_optimizer(clf, lr)
    ids, seg = batch_of(train_set)
    y = torch.tensor([lab for _, lab in train_set])
    curve = [train_step(clf, opt, get_lr(it, steps, lr, steps // 10), ids, seg, y) for it in range(steps)]
    clf.eval()
    return clf, curve


def p_true(clf, data):
    ids, seg = batch_of(data)
    with torch.no_grad():
        logits, _ = clf(ids, seg)
    return torch.softmax(logits, -1)[:, 1].tolist()


def accuracy(clf, data):
    return sum((p > 0.5) == y for p, (_, y) in zip(p_true(clf, data), data)) / len(data)


clf, curve = finetune(copy.deepcopy(bert.bert))
print(f"fine-tuned: training accuracy {accuracy(clf, train_set):.2f}, "
      f"held-out accuracy {accuracy(clf, test_set):.2f}")
torch.manual_seed(SEED + 1)
fresh = BertForPreTraining().bert           # the same, without pretraining
scratch, _ = finetune(fresh)
print(f"from scratch: training accuracy {accuracy(scratch, train_set):.2f}, "
      f"held-out accuracy {accuracy(scratch, test_set):.2f}")

# ===================================================== 7. asking in the pretraining format
def unrelated(sentence, country):
    """B for a judged sentence: from a document that names neither the hidden country nor the sentence's
    city or language (no hint), in the other sentence form."""
    last = sentence.split()[-1]
    docs = [doc for doc in DOCS if not any(w in (country, last) for x in doc for w in x.split())]
    return next(x for doc in docs for x in doc if x.split()[0] != sentence.split()[0])


def judge(sentence, country, b=None):
    """Hide the country; the sentence is true if the model puts it back. Asked in the pretraining format:
    the sentence as A, a sentence from an unrelated document as B (a NotNext pair, as in pretraining)."""
    b = b or unrelated(sentence, country)
    guess = fill(sentence.replace(country, "[MASK]"), 1, b)[0][0]
    return guess == country


right = sum(judge(s, s.split()[1] if s.startswith("in ") else s.split()[3]) == bool(y)
            for s, y in test_set)
print(f"fill-in, no labels: {right} of {len(test_set)} held-out sentences right")

# ===================================================== 8. one vector per sentence
def embed(enc, sentences):
    """Mean of the last vectors of the real tokens (not [PAD])."""
    e = [encode(s) for s in sentences]
    ids, seg = pad([x[0] for x in e]), pad([x[1] for x in e])
    h, _ = enc(ids, seg)
    keep = (ids != PAD).unsqueeze(-1).float()
    return (h * keep).sum(1) / keep.sum(1)


def cosine(a, b):
    """Cosine similarity of every row of a with every row of b."""
    return F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T


PAIRS = [(f"the capital of {c} is {x}", f"in {c} people speak {l}")
         for c, x, l in zip(COUNTRIES, CITIES, LANGS)]   # same country


def train_pairs(enc, pairs, steps=100, lr=0.003, scale=20.0):
    """Siamese training (as Sentence-BERT): one encoder embeds both sides;
    each sentence must pick its partner among all partners in the batch."""
    enc.train()
    opt = make_optimizer(enc, lr)
    left, right = zip(*pairs)
    labels = torch.arange(len(pairs))       # partner i is the right answer
    for it in range(steps):
        sim = cosine(embed(enc, left), embed(enc, right)) * scale
        loss = F.cross_entropy(sim, labels)
        for g in opt.param_groups:
            g["lr"] = get_lr(it, steps, lr, steps // 10)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    enc.eval()
    return enc


def nearest(enc):
    """For each capital sentence: cosine with each language sentence."""
    with torch.no_grad():
        left, right = zip(*PAIRS)
        return cosine(embed(enc, left), embed(enc, right))


before = nearest(bert.bert)
sbert = train_pairs(copy.deepcopy(bert.bert), PAIRS)
after = nearest(sbert)
for name, m in [("before pair training", before), ("after pair training", after)]:
    right = sum(int(m[i].argmax()) == i for i in range(len(PAIRS)))
    print(f"{name}: the nearest language sentence is the same country for {right} of {len(PAIRS)}")

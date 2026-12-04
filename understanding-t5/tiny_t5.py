# tiny_t5.py · Copyright (c) 2026 Alireza Bayat Makou · SPDX-License-Identifier: MIT
# License text: https://github.com/alirezabayatmk/language-modeling/blob/main/LICENSE-CODE · Simulation: https://alirezabayatmk.github.io/language-modeling/understanding-t5/
"""tiny_t5.py: a tiny T5 in one file, built like T5 v1.0 (Raffel et al., 2020) and Hugging Face's T5ForConditionalGeneration.

SentencePiece unigram tokens with sentinels <extra_id_k>; an encoder (every token reads every token) and a decoder
(each target token reads the earlier target tokens, then the encoder's output through cross-attention); relative
position buckets instead of position vectors; RMS LayerNorm without bias, before each sub-layer; no biases anywhere;
a ReLU feed-forward layer; one embedding table for the encoder input, the decoder input and the output (× d^-0.5).
Pretraining: span corruption (15% of the tokens, mean span length 3). Then text-to-text fine-tuning on closed-book
questions: the answer must come from the parameters, the input names only the question. Only the sizes are tiny.
Run: python tiny_t5.py   (CPU only; on a laptop about 5 minutes: pretraining, 8,000 steps, about 3, then fine-tuning twice)
"""
import collections
import copy
import io
import math
import os
import random
import tempfile

import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)            # one thread: the same numbers on every machine (sums in a fixed order)

# ===================================================== 0. settings
WORLD = [   # country, capital, language, continent
    ("france", "paris", "french", "europe"), ("italy", "rome", "italian", "europe"), ("spain", "madrid", "spanish", "europe"),
    ("japan", "tokyo", "japanese", "asia"), ("germany", "berlin", "german", "europe"), ("china", "beijing", "chinese", "asia"),
    ("greece", "athens", "greek", "europe"), ("russia", "moscow", "russian", "europe"), ("portugal", "lisbon", "portuguese", "europe"),
    ("poland", "warsaw", "polish", "europe"), ("egypt", "cairo", "arabic", "africa"), ("sweden", "stockholm", "swedish", "europe"),
    ("norway", "oslo", "norwegian", "europe"), ("finland", "helsinki", "finnish", "europe"), ("turkey", "ankara", "turkish", "asia"),
    ("hungary", "budapest", "hungarian", "europe"), ("korea", "seoul", "korean", "asia"), ("thailand", "bangkok", "thai", "asia"),
    ("vietnam", "hanoi", "vietnamese", "asia"), ("kenya", "nairobi", "swahili", "africa"), ("peru", "lima", "spanish", "america"),
    ("brazil", "brasilia", "portuguese", "america"), ("cuba", "havana", "spanish", "america"), ("ukraine", "kyiv", "ukrainian", "europe"),
    ("romania", "bucharest", "romanian", "europe"), ("denmark", "copenhagen", "danish", "europe"), ("iran", "tehran", "persian", "asia"),
    ("austria", "vienna", "german", "europe"), ("bulgaria", "sofia", "bulgarian", "europe"), ("indonesia", "jakarta", "indonesian", "asia"),
    ("chile", "santiago", "spanish", "america"), ("serbia", "belgrade", "serbian", "europe")]
RELATIONS = ["capital", "language", "continent"]
# every fact in 4 phrasings; each pretraining step picks one per fact at random (more ways to say a fact: Allen-Zhu & Li 2024)
TEMPLATES = {"capital": ["the capital of {c} is {x}.", "{x} is the capital of {c}.", "{c} has its capital in {x}.", "the city of {x} is the capital of {c}."],
             "language": ["in {c} people speak {x}.", "people in {c} speak {x}.", "{x} is spoken in {c}.", "the language of {c} is {x}."],
             "continent": ["{c} is in {x}.", "{c} lies in {x}.", "{x} is where {c} is.", "the continent of {c} is {x}."]}
QUESTIONS = {"capital": "question: what is the capital of {c}?", "language": "question: what language do people speak in {c}?",
             "continent": "question: on which continent is {c}?"}
fact = lambda w, r: w[1 + RELATIONS.index(r)]
COUNTRIES = [w[0] for w in WORLD]
CORPUS = [t.format(c=w[0], x=fact(w, r)) for w in WORLD for r in RELATIONS for t in TEMPLATES[r]]   # every sentence the documents use
DOCS = [" ".join(TEMPLATES[r][0].format(c=w[0], x=fact(w, r)) for r in RELATIONS) for w in WORLD]   # each country in the first phrasing
# fine-tuning, text to text: "question: …" in, the answer out (closed book: no passage with the answer)
QA = [(QUESTIONS[r].format(c=w[0]), fact(w, r)) for w in WORLD for r in RELATIONS]
HELD_OUT = sorted(random.Random(100).sample(QA, len(QA) // 4), key=QA.index)   # 25% of the questions: never fine-tuned on
QA_TRAIN = [q for q in QA if q not in HELD_OUT]

SP_VOCAB = 147                      # SentencePiece pieces (T5: 32,000), then the sentinels
EXTRA_IDS = 4                       # sentinels <extra_id_0> … <extra_id_3> (T5: 100), the last IDs of the vocabulary
D, H, D_KV, D_FF = 16, 2, 8, 64     # d_model, heads, size per head, feed-forward size (T5-base: 768, 12, 64, 3072)
LAYERS = 2                          # encoder layers, and as many decoder layers
NUM_BUCKETS, MAX_DISTANCE = 32, 128 # relative position buckets, as in T5
NOISE, MEAN_SPAN = 0.15, 3.0        # span corruption: 15% of the tokens, spans of 3 on average
STEPS, LR, LR_CONST, SEED = 8000, 0.01, 300, 0   # learning rate: constant, then ∝ 1/√step (T5's shape)
WD, BETAS, EPS, CLIP = 0.01, (0.9, 0.999), 1e-8, 1.0
LOG_EVERY = 20                      # record the monitor loss every 20 steps
MIX = len(WORLD) // 2               # fine-tuning: span-corruption documents added to every step
EPS_LN = 1e-6

# ===================================================== 1. tokenizer: SentencePiece, unigram language model (Kudo, 2018)
TOK_TEXT = CORPUS + [q for q, _ in QA] + [a for _, a in QA]   # all text the model will see (T5: C4 + WMT languages)
# the seed vocabulary: every substring of every word (▁ marks a word start), with its count (Kudo 2018, section 3.2).
# SentencePiece can find frequent substrings itself; passing the full list keeps the seed exactly as described (and shown).
seed = collections.Counter()
for s in TOK_TEXT:
    for w in s.split():
        w = "▁" + w
        for i in range(len(w)):
            for j in range(i + 1, len(w) + 1):
                if w[i:j] != "▁":
                    seed[w[i:j]] += 1
_dir = tempfile.mkdtemp()
seed_file = os.path.join(_dir, "seed.tsv")
with open(seed_file, "w", encoding="utf-8") as f:
    f.write("".join(f"{p}\t{c}\n" for p, c in seed.most_common()))
_model = io.BytesIO()
spm.SentencePieceTrainer.train(
    sentence_iterator=iter(TOK_TEXT), model_writer=_model, model_type="unigram", vocab_size=SP_VOCAB,
    seed_sentencepieces_file=seed_file, pad_id=0, eos_id=1, unk_id=2, bos_id=-1,   # T5's IDs: <pad> 0, </s> 1, <unk> 2, no BOS
    character_coverage=1.0, num_threads=1, minloglevel=2)
sp = spm.SentencePieceProcessor(model_proto=_model.getvalue())
vocab = [sp.id_to_piece(i) for i in range(SP_VOCAB)] + [f"<extra_id_{k}>" for k in reversed(range(EXTRA_IDS))]
V = len(vocab)
PAD, EOS, UNK = 0, 1, 2
SENT = lambda k: V - 1 - k          # <extra_id_k>: counted down from the last ID, as in T5


def encode(text):
    """Text -> piece IDs, then </s> (T5 appends it to every input and every target)."""
    return sp.encode(text) + [EOS]


def decode(ids):
    out = []
    for i in ids:
        if i == EOS:
            break
        out.append(vocab[i] if i >= SP_VOCAB else sp.id_to_piece(i))
    return "".join(out).replace("▁", " ").strip()


# ===================================================== 2. span corruption (t5/data/preprocessors.py)
def random_segmentation(n, k, gen):
    """Split n items into k non-empty segments at random: the k lengths."""
    cuts = torch.zeros(n - 1, dtype=torch.long)
    cuts[:k - 1] = 1
    cuts = cuts[torch.randperm(n - 1, generator=gen)]
    seg = torch.cumsum(torch.cat([torch.zeros(1, dtype=torch.long), cuts]), 0)
    return torch.bincount(seg, minlength=k)


def random_spans_noise_mask(length, gen, roll=True):
    """Which tokens to drop: 15% of them, in spans of 3 on average; spans alternate, starting with non-noise.
    roll: shift the mask by a random offset (T5's random_roll); without it a single span always ends the text."""
    n_noise = min(max(round(length * NOISE), 1), length - 1)
    n_spans = max(round(n_noise / MEAN_SPAN), 1)
    noise_len = random_segmentation(n_noise, n_spans, gen)
    keep_len = random_segmentation(length - n_noise, n_spans, gen)
    mask = torch.cat([torch.cat([torch.zeros(a, dtype=torch.bool), torch.ones(b, dtype=torch.bool)])
                      for a, b in zip(keep_len.tolist(), noise_len.tolist())])
    if roll:
        mask = torch.roll(mask, int(torch.randint(length, (1,), generator=gen)))
    return mask


def to_sentinels(ids, mask):
    """Replace each run of masked tokens by one sentinel, <extra_id_0> for the first run, then _1, …"""
    out, k = [], 0
    for i, (t, m) in enumerate(zip(ids, mask)):
        if not m:
            out.append(t)
        elif i == 0 or not mask[i - 1]:
            out.append(SENT(k)); k += 1
    return out


def span_corrupt(text, gen):
    """One pretraining pair: input = the text with each dropped span replaced by a sentinel;
    target = the sentinels, each followed by the span it replaced (the kept runs become sentinels)."""
    ids = sp.encode(text)
    mask = random_spans_noise_mask(len(ids), gen).tolist()
    return to_sentinels(ids, mask) + [EOS], to_sentinels(ids, [not m for m in mask]) + [EOS], mask


def pad(rows, value=PAD):
    L = max(len(r) for r in rows)
    return torch.tensor([r + [value] * (L - len(r)) for r in rows])


def shift_right(labels):
    """Decoder input: the target moved one place right, <pad> as the start token (T5's decoder_start_token_id)."""
    dec = torch.cat([torch.full_like(labels[:, :1], PAD), labels[:, :-1]], 1)
    return dec.masked_fill(dec == -100, PAD)                # padding of the targets (-100) becomes <pad>


# ===================================================== 3. model (as Hugging Face's T5ForConditionalGeneration)
class T5LayerNorm(nn.Module):
    """RMS norm: divide by the root mean square, times a learned scale. No mean subtraction, no bias."""
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(D))

    def forward(self, x):
        variance = x.pow(2).mean(-1, keepdim=True)
        return self.weight * (x * torch.rsqrt(variance + EPS_LN))


def relative_position_bucket(rel, bidirectional, num_buckets=NUM_BUCKETS, max_distance=MAX_DISTANCE):
    """rel = key position - query position -> bucket: exact for small distances, log-spaced up to max_distance."""
    bucket = 0
    if bidirectional:
        num_buckets //= 2
        bucket = (rel > 0).long() * num_buckets          # keys after the query get the upper half
        n = rel.abs()
    else:
        n = -torch.clamp(rel, max=0)                       # decoder: only keys before (or at) the query
    max_exact = num_buckets // 2
    large = max_exact + (torch.log(n.float().clamp(min=1) / max_exact) / math.log(max_distance / max_exact)
                         * (num_buckets - max_exact)).long()
    large = torch.clamp(large, max=num_buckets - 1)
    return bucket + torch.where(n < max_exact, n, large)


class T5Attention(nn.Module):
    """Multi-head attention without biases and without dividing by √d_kv (T5 folds the scale into the init).
    has_bias: this layer owns the relative position bias table (the first layer of each stack); the other
    layers reuse its bias. Cross-attention has none: queries from the decoder, keys and values from the encoder."""
    def __init__(self, has_bias, bidirectional):
        super().__init__()
        self.q, self.k, self.v = (nn.Linear(D, H * D_KV, bias=False) for _ in range(3))
        self.o = nn.Linear(H * D_KV, D, bias=False)
        self.bidirectional = bidirectional
        self.relative_attention_bias = nn.Embedding(NUM_BUCKETS, H) if has_bias else None

    def compute_bias(self, Tq, Tk):
        rel = torch.arange(Tk)[None, :] - torch.arange(Tq)[:, None]          # key position - query position
        b = self.relative_attention_bias(relative_position_bucket(rel, self.bidirectional))   # (Tq, Tk, H)
        return b.permute(2, 0, 1)[None]                                        # (1, H, Tq, Tk)

    def forward(self, x, kv=None, mask=None, bias=None):
        B, Tq, _ = x.size()
        kv = x if kv is None else kv
        split = lambda t: t.view(B, -1, H, D_KV).transpose(1, 2)           # (B, H, T, d_kv)
        q, k, v = split(self.q(x)), split(self.k(kv)), split(self.v(kv))
        if bias is None:
            bias = self.compute_bias(Tq, kv.size(1)) if self.relative_attention_bias is not None else torch.zeros(1, H, Tq, kv.size(1))
        scores = q @ k.transpose(-2, -1) + bias                                # no / √d_kv in T5
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        A = F.softmax(scores, dim=-1)
        z = (A @ v).transpose(1, 2).reshape(B, Tq, H * D_KV)
        return self.o(z), bias


class T5DenseReLU(nn.Module):
    """Feed-forward: wo(ReLU(wi(x))), no biases (T5 v1.0)."""
    def __init__(self):
        super().__init__()
        self.wi = nn.Linear(D, D_FF, bias=False)
        self.wo = nn.Linear(D_FF, D, bias=False)

    def forward(self, x):
        return self.wo(F.relu(self.wi(x)))


class T5Block(nn.Module):
    """Pre-norm: x = x + SelfAttn(LN(x)); (decoder) x = x + CrossAttn(LN(x), encoder output); x = x + FFN(LN(x))."""
    def __init__(self, decoder, first):
        super().__init__()
        self.ln_self, self.self_attn = T5LayerNorm(), T5Attention(first, bidirectional=not decoder)
        self.decoder = decoder
        if decoder:
            self.ln_cross, self.cross_attn = T5LayerNorm(), T5Attention(False, bidirectional=True)
        self.ln_ff, self.ff = T5LayerNorm(), T5DenseReLU()

    def forward(self, x, mask, bias, enc=None, enc_mask=None):
        a, bias = self.self_attn(self.ln_self(x), mask=mask, bias=bias)
        x = x + a
        if self.decoder:
            c, _ = self.cross_attn(self.ln_cross(x), kv=enc, mask=enc_mask)
            x = x + c
        return x + self.ff(self.ln_ff(x)), bias


class T5Stack(nn.Module):
    def __init__(self, shared, decoder):
        super().__init__()
        self.embed_tokens = shared                          # one table for encoder and decoder
        self.block = nn.ModuleList([T5Block(decoder, i == 0) for i in range(LAYERS)])
        self.final_layer_norm = T5LayerNorm()
        self.decoder = decoder

    def forward(self, ids, pad_mask, enc=None, enc_mask=None):
        x = self.embed_tokens(ids)                          # no position vectors: positions enter as attention biases
        T = ids.size(1)
        mask = pad_mask[:, None, None, :]                   # every query may read every real key ...
        if self.decoder:
            mask = mask & torch.tril(torch.ones(T, T, dtype=torch.bool))[None, None]   # ... decoder: only earlier ones
        bias = None
        for blk in self.block:
            x, bias = blk(x, mask, bias, enc, enc_mask)     # layer 1 computes the position bias, the others reuse it
        return self.final_layer_norm(x)


class T5ForConditionalGeneration(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Embedding(V, D)
        self.encoder = T5Stack(self.shared, decoder=False)
        self.decoder = T5Stack(self.shared, decoder=True)
        self.apply(init_weights)

    def encode(self, ids):
        m = ids != PAD
        return self.encoder(ids, m), m

    def decode(self, dec_ids, enc, enc_mask):
        h = self.decoder(dec_ids, torch.ones_like(dec_ids, dtype=torch.bool), enc, enc_mask[:, None, None, :])
        return (h * D ** -0.5) @ self.shared.weight.T      # tied output layer, after the d^-0.5 rescale

    def forward(self, ids, labels):
        enc, m = self.encode(ids)
        logits = self.decode(shift_right(labels), enc, m)
        loss = F.cross_entropy(logits.reshape(-1, V), labels.reshape(-1), ignore_index=-100)   # target tokens only
        return logits, loss


def init_weights(m):
    """T5's start (Mesh TensorFlow, as Hugging Face's _init_weights, factor 1): each matrix from N(0, σ²), σ by its input size."""
    if isinstance(m, T5ForConditionalGeneration):
        nn.init.normal_(m.shared.weight, 0.0, 1.0)
    if isinstance(m, T5Attention):
        nn.init.normal_(m.q.weight, 0.0, (D * D_KV) ** -0.5)
        nn.init.normal_(m.k.weight, 0.0, D ** -0.5)
        nn.init.normal_(m.v.weight, 0.0, D ** -0.5)
        nn.init.normal_(m.o.weight, 0.0, (H * D_KV) ** -0.5)
        if m.relative_attention_bias is not None:
            nn.init.normal_(m.relative_attention_bias.weight, 0.0, D ** -0.5)
    if isinstance(m, T5DenseReLU):
        nn.init.normal_(m.wi.weight, 0.0, D ** -0.5)
        nn.init.normal_(m.wo.weight, 0.0, D_FF ** -0.5)


# ===================================================== 4. pretraining: span corruption
def make_doc(w, gen):
    """A document about country w: each fact in a random phrasing; half the time in reverse order."""
    sents = [TEMPLATES[r][int(torch.randint(4, (1,), generator=gen))].format(c=w[0], x=fact(w, r)) for r in RELATIONS]
    if float(torch.rand(1, generator=gen)) < 0.5:
        sents = sents[::-1]
    return " ".join(sents)


def make_batch(gen, k=None):
    """One document per country (or the first k), new phrasings and new random spans every step."""
    pairs = [span_corrupt(make_doc(w, gen), gen) for w in WORLD[:k]]
    return pad([p[0] for p in pairs]), pad([p[1] for p in pairs], -100)


def make_optimizer(m, lr=LR):
    """AdamW; no weight decay on the norm scales (T5 itself: AdaFactor, no weight decay)."""
    decay = [p for n, p in m.named_parameters() if "ln" not in n and "layer_norm" not in n]
    nodecay = [p for n, p in m.named_parameters() if "ln" in n or "layer_norm" in n]
    return torch.optim.AdamW([{"params": decay, "weight_decay": WD}, {"params": nodecay, "weight_decay": 0.0}],
                             lr=lr, betas=BETAS, eps=EPS)


def get_lr(it, lr=LR, const=LR_CONST):
    """T5's shape: constant for the first steps, then ∝ 1/√step (inverse square root)."""
    return lr * math.sqrt(const / max(it + 1, const))


def train_step(m, opt, lr, ids, labels):
    for g in opt.param_groups:
        g["lr"] = lr
    loss = m(ids, labels)[1]                # forward: loss on the target tokens
    opt.zero_grad(set_to_none=True)
    loss.backward()                         # backward: every gradient
    torch.nn.utils.clip_grad_norm_(m.parameters(), CLIP)
    opt.step()                              # AdamW update
    return loss.item()


def fill_loss(m, gen_seed=123):
    """Monitor: the loss on fixed corruptions of the documents (4 each, first phrasing)."""
    g = torch.Generator().manual_seed(gen_seed)
    pairs = [span_corrupt(doc, g) for doc in DOCS for _ in range(4)]
    m.eval()
    with torch.no_grad():
        loss = m(pad([p[0] for p in pairs]), pad([p[1] for p in pairs], -100))[1].item()
    m.train()
    return loss


def pretrain():
    torch.manual_seed(SEED)                 # a fixed random start
    model = T5ForConditionalGeneration()
    opt = make_optimizer(model)
    gen = torch.Generator().manual_seed(1472)  # the same spans every run (seed 1472: step 1 drops "is paris." from document 1)
    losses = [fill_loss(model)]             # the monitor, every LOG_EVERY steps
    for it in range(STEPS):
        ids, labels = make_batch(gen)
        train_step(model, opt, get_lr(it), ids, labels)
        if (it + 1) % LOG_EVERY == 0:
            losses.append(fill_loss(model))
    model.eval()
    return model, losses


# ===================================================== 5. using it: greedy decoding, token by token
@torch.no_grad()
def generate(m, text, max_len=8, ids=None):
    """Encode once; then the decoder starts from <pad> and appends its best token until </s>."""
    enc, mask = m.encode(torch.tensor([ids if ids is not None else encode(text)]))
    out = [PAD]
    for _ in range(max_len):
        nxt = int(m.decode(torch.tensor([out]), enc, mask)[0, -1].argmax())
        out.append(nxt)
        if nxt == EOS:
            break
    return out[1:]


# ===================================================== 6. fine-tuning, text to text: closed-book questions
def qa_batch(data):
    return pad([encode(q) for q, _ in data]), pad([encode(a) for _, a in data], -100)


def stack(a, b, value):
    """Two padded batches as one: pad both to the longer row length, then put b under a."""
    n = max(a.size(1), b.size(1))
    fit = lambda x: torch.cat([x, torch.full((x.size(0), n - x.size(1)), value)], 1)
    return torch.cat([fit(a), fit(b)])


def finetune(model, steps=1000, lr=0.001, mix=MIX):
    """The same model, the same loss, new text: a question in, its answer out. Every step also repeats span corruption
    on `mix` random documents, so the stored facts stay in use (T5's paper mixes tasks in a similar way)."""
    model.train()
    opt = make_optimizer(model, lr)
    gen = torch.Generator().manual_seed(77)
    ids, labels = qa_batch(QA_TRAIN)
    curve = []
    for it in range(steps):
        x, y = ids, labels
        if mix:
            pick = torch.randperm(len(WORLD), generator=gen)[:mix].tolist()
            pairs = [span_corrupt(make_doc(WORLD[i], gen), gen) for i in pick]
            x, y = stack(ids, pad([p[0] for p in pairs]), PAD), stack(labels, pad([p[1] for p in pairs], -100), -100)
        curve.append(train_step(model, opt, lr, x, y))
    model.eval()
    return model, curve


def fill_in(m, text, span):
    """Drop a span of the text for <extra_id_0>; the model's guess (pretraining format)."""
    ids, w = sp.encode(text), sp.encode(span)
    k = next(i for i in range(len(ids)) if ids[i:i + len(w)] == w)
    out = generate(m, None, ids=ids[:k] + [SENT(0)] + ids[k + len(w):] + [EOS])
    return decode([t for t in out if t < SP_VOCAB or t == EOS])


def answers(m, data):
    return [decode(generate(m, q)) for q, _ in data]


if __name__ == "__main__":
    print("vocabulary:", V, "tokens")
    print("document 1:", " ".join(vocab[i] for i in encode(DOCS[0])))
    t5, losses = pretrain()
    print(f"parameters: {sum(p.numel() for p in t5.parameters()):,}")
    print(f"span-corruption loss: start {losses[0]:.4f}, after {STEPS} steps {losses[-1]:.4f}")
    fills = [fill_in(t5, doc, " ".join(TEMPLATES[r][0].format(c=w[0], x=fact(w, r)).split()[-2:])) for doc, w in zip(DOCS, WORLD) for r in RELATIONS]
    print("fill in (pretraining format):", sum(f.rstrip(".").split()[-1:] == [fact(w, r)] for f, (w, r) in zip(fills, [(w, r) for w in WORLD for r in RELATIONS])), "of", len(fills))
    ft, curve = finetune(copy.deepcopy(t5))
    print(f"fine-tuning loss: first step {curve[0]:.4f}, last step {curve[-1]:.4f}")
    tr = answers(ft, QA_TRAIN); ho = answers(ft, HELD_OUT)
    print("training questions right:", sum(a == b for (_, a), b in zip(QA_TRAIN, tr)), "of", len(QA_TRAIN))
    print("held-out questions right:", sum(a == b for (_, a), b in zip(HELD_OUT, ho)), "of", len(HELD_OUT), list(zip([a for _, a in HELD_OUT], ho)))
    torch.manual_seed(SEED + 1)
    scratch, _ = finetune(T5ForConditionalGeneration())      # the same fine-tuning, without pretraining
    print("from scratch, held-out right:", sum(a == b for (_, a), b in zip(HELD_OUT, answers(scratch, HELD_OUT))), "of", len(HELD_OUT))

# tiny_moe.py · Copyright (c) 2026 Alireza Bayat Makou · SPDX-License-Identifier: MIT
# License text: https://github.com/alirezabayatmk/language-modeling/blob/main/LICENSE-CODE · Simulation: https://alirezabayatmk.github.io/language-modeling/mixture-of-experts/
"""tiny_moe.py: a tiny mixture-of-experts language model in one file, built like OLMoE-1B-7B (Muennighoff et al., 2024)
and Hugging Face's OlmoeForCausalLM; only the sizes are tiny.

A decoder-only Transformer that predicts the next token. Each layer: RMS norm, causal multi-head attention (QK-norm,
RoPE), add; RMS norm, a mixture-of-experts layer, add. The MoE layer: a router scores all experts for each token,
softmax over all of them, keep the top k (no renormalization); each chosen expert (a SwiGLU network) processes the token,
its output is weighted by its router probability and the k outputs are added. Every token goes to its k experts
(dropless routing). Training loss: cross-entropy + 0.01 load-balancing loss + 0.001 router z-loss. Byte-level BPE
tokens (as GPT-NeoX's tokenizer, which OLMoE uses). AdamW, cosine schedule with warmup, all as in OLMoE.
A dense twin (one SwiGLU network instead of the experts) is the same code with MLP = "dense".
Run: python tiny_moe.py   (CPU only; about 40 seconds on a laptop)
"""
import math
import random
from collections import Counter

import regex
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
TEMPLATES = {"capital": ["the capital of {c} is {x}.", "{c} has its capital in {x}."],   # the fact comes last: predictable
             "language": ["in {c} people speak {x}.", "people in {c} speak {x}."],
             "continent": ["{c} is in {x}.", "{c} lies in {x}."]}
GEO = [t.format(c=w[0], x=w[1 + RELATIONS.index(r)]) for w in WORLD for r in RELATIONS for t in TEMPLATES[r]]
SUMS = [f"{a} plus {b} is {a + b}." for a in range(10) for b in range(10)] + \
       [f"{a} minus {b} is {a - b}." for a in range(10) for b in range(a + 1)]
SENTENCES = GEO + SUMS              # two kinds of text: 192 facts about countries, 155 sums with digits

NUM_MERGES = 250                    # tokenizer: 2 special + 256 bytes + 250 merges (OLMoE: 50,280 tokens)
D, H, LAYERS = 8, 2, 2              # width, heads (4 numbers each), layers (OLMoE: 2,048, 16 heads, 16 layers)
E, K, D_EXPERT = 8, 2, 16           # experts per layer, experts per token, expert width (OLMoE: 64, 8, 1,024)
MLP = "moe"                         # "moe", or "dense": one SwiGLU network of width D_DENSE instead
D_DENSE = K * D_EXPERT              # the dense twin with the same active weights (E * D_EXPERT: the same total weights)
LB_W, Z_W = 0.01, 0.001             # loss weights: load balancing, router z-loss (OLMoE: the same)
T, B = 16, 32                       # tokens per window, windows per step
STEPS, LR, WARMUP, SEED = 2000, 0.02, 100, 0
WD, BETAS, EPS, CLIP, STD = 0.1, (0.9, 0.95), 1e-8, 1.0, 0.02   # AdamW and init as OLMoE
ROPE_THETA, EPS_LN = 10000.0, 1e-5
LOG_EVERY = 20

# ===================================================== 1. tokenizer: byte-level BPE (GPT-2 / GPT-NeoX style)
EOT, PAD = "<|endoftext|>", "<|padding|>"
# pre-tokenizer: GPT-2's pattern; a space stays at the start of the next word
PAT = regex.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")


def bytes_to_unicode():
    """GPT-2's table: every byte gets a printable character (the space byte 32 becomes 'Ġ')."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, map(chr, cs)))


BYTE = bytes_to_unicode()
pre_tokenize = lambda text: ["".join(BYTE[b] for b in w.encode("utf-8")) for w in PAT.findall(text)]

word_counts = Counter(w for s in SENTENCES for w in pre_tokenize(s))
vocab = [EOT, PAD] + sorted(BYTE.values())          # IDs 0, 1, then the 256 bytes (in code point order)
stoi = {t: i for i, t in enumerate(vocab)}
splits = {w: list(w) for w in word_counts}           # every word starts as its bytes
merges = []
while len(merges) < NUM_MERGES:
    counts = Counter()
    for w, n in word_counts.items():
        s = splits[w]
        for p in zip(s, s[1:]):
            counts[p] += n                            # pairs are counted inside words, weighted by the word's count
    best = max(counts, key=lambda p: (counts[p], -stoi[p[0]], -stoi[p[1]]))   # ties: the smaller IDs (as HF tokenizers)
    merges.append(best)
    vocab.append(best[0] + best[1]); stoi[vocab[-1]] = len(vocab) - 1
    for w in splits:
        s, out, i = splits[w], [], 0
        while i < len(s):
            if i < len(s) - 1 and (s[i], s[i + 1]) == best:
                out.append(s[i] + s[i + 1]); i += 2
            else:
                out.append(s[i]); i += 1
        splits[w] = out
V = len(vocab)
RANK = {p: r for r, p in enumerate(merges)}
EOT_ID = stoi[EOT]


def bpe(word):
    """Merge the pair with the lowest rank (the earliest merge) until none is left."""
    s = list(word)
    while len(s) > 1:
        pairs = [(RANK.get(p, 1e9), i) for i, p in enumerate(zip(s, s[1:]))]
        r, i = min(pairs)
        if r == 1e9:
            break
        s = s[:i] + [s[i] + s[i + 1]] + s[i + 2:]
    return s


def encode(text):
    return [stoi[t] for w in pre_tokenize(text) for t in bpe(w)]


def decode(ids):
    inv = {c: b for b, c in BYTE.items()}
    return bytes(inv[c] for i in ids if i > 1 for c in vocab[i]).decode("utf-8", errors="replace")


# ===================================================== 2. data: documents joined by <|endoftext|>, cut into windows
def make_stream(seed, rounds):
    """Each round: all sentences in a new random order, each one a document, each document after <|endoftext|>."""
    rng, ids = random.Random(seed), []
    for _ in range(rounds):
        order = SENTENCES[:]
        rng.shuffle(order)
        for s in order:
            ids += [EOT_ID] + encode(s)
    return torch.tensor(ids)


TRAIN, VAL = make_stream(1, 60), make_stream(2, 4)
EXAMPLE = [EOT_ID] + encode("the capital of france is paris.") + [EOT_ID] + encode("3 plus 4 is 7.")   # the worked example


def get_batch(data, gen, example=False):
    """B random windows of T + 1 tokens: inputs x = the first T, targets y = the last T (the next token at each place)."""
    ix = torch.randint(len(data) - T - 1, (B,), generator=gen)
    w = torch.stack([data[i:i + T + 1] for i in ix])
    if example:
        w[0] = torch.tensor(EXAMPLE[:T + 1])
    return w[:, :-1], w[:, 1:]


# ===================================================== 3. model (as Hugging Face's OlmoeForCausalLM; the same weight names)
class RMSNorm(nn.Module):
    """Divide by the root mean square, times a learned scale w. No mean subtraction, no bias."""
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(D))

    def forward(self, x):
        return self.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS_LN))


def rope(n):
    """RoPE angles: position p, pair i rotates by p * theta^(-2i/dh); 'rotate half' pairs number i with number i + dh/2."""
    dh = D // H
    inv_freq = 1.0 / ROPE_THETA ** (torch.arange(0, dh, 2).float() / dh)
    ang = torch.outer(torch.arange(n).float(), inv_freq)
    ang = torch.cat([ang, ang], -1)
    return ang.cos(), ang.sin()


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat([-x2, x1], -1)


class Attention(nn.Module):
    """Causal multi-head attention, no biases. QK-norm: RMS norm over the whole query and key vectors (all heads),
    then RoPE on each head, then softmax(q k^T / sqrt(d_head)) v. As many key/value heads as query heads."""
    def __init__(self):
        super().__init__()
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = (nn.Linear(D, D, bias=False) for _ in range(4))
        self.q_norm, self.k_norm = RMSNorm(), RMSNorm()

    def forward(self, x):
        b, t, _ = x.shape
        heads = lambda z: z.view(b, t, H, D // H).transpose(1, 2)              # (b, H, t, d_head)
        q, k, v = heads(self.q_norm(self.q_proj(x))), heads(self.k_norm(self.k_proj(x))), heads(self.v_proj(x))
        cos, sin = rope(t)
        q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
        s = q @ k.transpose(-2, -1) / math.sqrt(D // H)
        s = s.masked_fill(torch.ones(t, t, dtype=torch.bool).triu(1), float("-inf"))   # no looking ahead
        out = (s.softmax(-1) @ v).transpose(1, 2).reshape(b, t, D)
        return self.o_proj(out)


class SwiGLU(nn.Module):
    """One expert (OlmoeMLP): down( silu(x W_gate) * (x W_up) ). Also the dense twin's MLP, with a larger width."""
    def __init__(self, width):
        super().__init__()
        self.gate_proj, self.up_proj = nn.Linear(D, width, bias=False), nn.Linear(D, width, bias=False)
        self.down_proj = nn.Linear(width, D, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MoE(nn.Module):
    """The router scores the E experts (softmax over all E), keeps the top K; each chosen expert runs on the token and
    its output is weighted by its router probability (not renormalized over the K). Dropless: no token is skipped."""
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(D, E, bias=False)                                  # the router: one column per expert
        self.experts = nn.ModuleList(SwiGLU(D_EXPERT) for _ in range(E))

    def forward(self, x):
        h = x.reshape(-1, D)
        logits = self.gate(h)                                                   # (tokens, E)
        probs = logits.float().softmax(-1)
        weights, chosen = probs.topk(K, -1)                                     # (tokens, K): the gate values, the experts
        out = torch.zeros_like(h)
        for e in range(E):
            rows, slot = torch.where(chosen == e)                               # the tokens that chose expert e
            if len(rows):
                out.index_add_(0, rows, self.experts[e](h[rows]) * weights[rows, slot, None])
        self.stats = (logits, probs, chosen)                                    # for the auxiliary losses
        return out.view_as(x)


class Block(nn.Module):
    def __init__(self, mlp):
        super().__init__()
        self.input_layernorm, self.self_attn = RMSNorm(), Attention()
        self.post_attention_layernorm = RMSNorm()
        self.mlp = MoE() if mlp == "moe" else SwiGLU(D_DENSE)

    def forward(self, x):
        x = x + self.self_attn(self.input_layernorm(x))
        return x + self.mlp(self.post_attention_layernorm(x))


class TinyLM(nn.Module):
    def __init__(self, mlp=MLP):
        super().__init__()
        self.embed_tokens = nn.Embedding(V, D)
        self.layers = nn.ModuleList(Block(mlp) for _ in range(LAYERS))
        self.norm = RMSNorm()
        self.lm_head = nn.Linear(D, V, bias=False)                              # not tied to the embedding (OLMoE)
        for p in self.parameters():
            if p.dim() == 2:                                                    # every matrix: normal, std 0.02, cut at ±3 std
                nn.init.trunc_normal_(p, std=STD, a=-3 * STD, b=3 * STD)

    def forward(self, ids, targets=None):
        x = self.embed_tokens(ids)
        for blk in self.layers:
            x = blk(x)
        logits = self.lm_head(self.norm(x))
        if targets is None:
            return logits, None
        ce = F.cross_entropy(logits.view(-1, V), targets.reshape(-1))
        lb, z = aux_losses(self)
        return logits, (ce + LB_W * lb + Z_W * z, ce, lb, z)


def aux_losses(m):
    """Load balancing (Switch / OLMoE eq. 3): E * sum_i f_i P_i, f_i = share of the token-to-expert assignments that go to
    expert i (no gradient: counts), P_i = mean router probability of expert i. Router z-loss (OLMoE eq. 4): mean of
    (log sum_j exp(logit_j))^2. Both averaged over the layers (as MegaBlocks, OLMoE's MoE library)."""
    lbs, zs = [], []
    for blk in m.layers:
        if not isinstance(blk.mlp, MoE):
            return torch.zeros(()), torch.zeros(())
        logits, probs, chosen = blk.mlp.stats
        f = F.one_hot(chosen, E).sum((0, 1)).float() / chosen.numel()
        lbs.append(E * (f * probs.mean(0)).sum())
        zs.append(torch.logsumexp(logits.float(), -1).pow(2).mean())
    return torch.stack(lbs).mean(), torch.stack(zs).mean()


def count_params(m):
    """Total weights, and the weights one token uses (only K of the E experts per layer)."""
    total = sum(p.numel() for p in m.parameters())
    unused = sum(sum(p.numel() for p in blk.mlp.experts[0].parameters()) * (E - K) for blk in m.layers if isinstance(blk.mlp, MoE))
    return total, total - unused


# ===================================================== 4. training (AdamW, cosine schedule with warmup, as OLMo / OLMoE)
def get_lr(it):
    """Warmup from 0.1 x LR to LR, then a cosine down to 0.1 x LR (OLMo's cosine_with_warmup, alpha_f = 0.1)."""
    if it < WARMUP:
        return 0.1 * LR + 0.9 * LR * it / WARMUP
    q = (it - WARMUP) / (STEPS - WARMUP)
    return 0.1 * LR + 0.9 * LR * 0.5 * (1 + math.cos(math.pi * q))


def train_step(m, opt, it, xb, yb):
    for g in opt.param_groups:
        g["lr"] = get_lr(it)
    _, (loss, ce, lb, z) = m(xb, yb)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), CLIP)
    opt.step()
    return loss.item(), ce.item(), lb.item(), z.item()


@torch.no_grad()
def eval_ce(m, data, n=40):
    gen = torch.Generator().manual_seed(123)
    m.eval()
    out = sum(F.cross_entropy(m(x)[0].view(-1, V), y.reshape(-1)).item() for x, y in (get_batch(data, gen) for _ in range(n))) / n
    m.train()
    return out


def expert_load(m):
    """Share of the token-to-expert assignments per expert, per layer, in the last batch."""
    return [F.one_hot(blk.mlp.stats[2], E).sum((0, 1)).float().div(blk.mlp.stats[2].numel()).tolist()
            for blk in m.layers if isinstance(blk.mlp, MoE)]


def train(mlp=MLP, seed=SEED, steps=None, lb_w=None, on_step=None):
    """Pretrain from scratch; returns the model and its log (loss parts, validation loss, expert load)."""
    global STEPS, LB_W
    old = STEPS, LB_W
    STEPS, LB_W = steps or STEPS, LB_W if lb_w is None else lb_w
    torch.manual_seed(seed)
    m = TinyLM(mlp)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, betas=BETAS, eps=EPS, weight_decay=WD)   # decays all weights (OLMoE)
    gen = torch.Generator().manual_seed(seed)
    log = {"step": [], "loss": [], "ce": [], "lb": [], "z": [], "val": [], "load": []}
    for it in range(STEPS):
        xb, yb = get_batch(TRAIN, gen, example=(it == 0))
        if on_step:
            on_step(it, m, opt, xb, yb)
        parts = train_step(m, opt, it, xb, yb)
        if it % LOG_EVERY == 0 or it == STEPS - 1:
            log["step"].append(it + 1)
            for k, v in zip(("loss", "ce", "lb", "z"), parts):
                log[k].append(v)
            log["load"].append(expert_load(m))
            log["val"].append(eval_ce(m, VAL, 8))
    STEPS, LB_W = old
    return m, log


# ===================================================== 5. using it: greedy generation
@torch.no_grad()
def generate(m, prompt, max_new=6):
    ids = [EOT_ID] + encode(prompt)
    m.eval()
    for _ in range(max_new):
        nxt = int(m(torch.tensor([ids[-T:]]))[0][0, -1].argmax())
        ids.append(nxt)
        if nxt == EOT_ID or vocab[nxt] == ".":
            break
    m.train()
    return decode(ids[1 + len(encode(prompt)):])


if __name__ == "__main__":
    print(f"vocabulary: {V} tokens; training stream: {len(TRAIN):,} tokens; example: {[vocab[i] for i in EXAMPLE]}")
    m, log = train()
    tot, act = count_params(m)
    print(f"weights: {tot:,} in all, {act:,} per token")
    print(f"loss: start {log['ce'][0]:.3f}, after {STEPS} steps {log['ce'][-1]:.3f}; validation {log['val'][-1]:.3f}")
    for p in ["the capital of france is", "in japan people speak", "3 plus 4 is", "9 minus 5 is"]:
        print(f"{p!r} -> {generate(m, p)!r}")

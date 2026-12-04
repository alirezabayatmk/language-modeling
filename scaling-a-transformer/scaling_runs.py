# scaling_runs.py · Copyright (c) 2026 Alireza Bayat Makou · SPDX-License-Identifier: MIT
# The model and the training loop are adapted from nanoGPT, Copyright (c) 2022 Andrej Karpathy (MIT License).
# License text: https://github.com/alirezabayatmk/language-modeling/blob/main/LICENSE-CODE · Simulation: https://alirezabayatmk.github.io/language-modeling/scaling-a-transformer/
"""Scaling experiments: GPT-2-shaped models of nine sizes, trained on FineWeb-Edu (GPT-2 tokens), and the fits.

The model is the tiny GPT of the transformer simulation (nanoGPT: learned positions, pre-LayerNorm, GELU MLP of
width 4d, tied embeddings, no biases), made wider and deeper. The largest size has GPT-2 small's shape (d 768, 12 layers).
Every run sees each training token once (one epoch) and decays its learning rate over exactly its own length.

python scaling_runs.py GROUP   (on a GPU; finished runs in out/runs/ are skipped)
  pilot  learning rates at three sizes         iso    IsoFLOP runs: several sizes per budget C = 6ND
  seeds  two more seeds for one budget          ld     one size, several data amounts D
  ln     several sizes, one large D             mem    memory of one training step, per size
python scaling_runs.py fit     (on a CPU: the fits of section 6, from out/runs/)
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================================ 1. Settings (sizes, batch, budgets)
V, CTX, BATCH = 50257, 512, 32                     # GPT-2 vocabulary, context, sequences per step
TOKENS_PER_STEP = BATCH * CTX                      # 16,384 tokens per optimizer step
SIZES = {"S0": (64, 2), "S1": (128, 2), "S2": (192, 3), "S3": (256, 4), "S4": (320, 5),
         "S5": (384, 6), "S6": (512, 8), "S7": (640, 10), "S8": (768, 12)}   # name: (width d, layers L)
BUDGETS = [3e15, 1e16, 3e16, 1e17]                 # compute budgets in FLOPs, C = 6 N D
FIRST_GUESS = lambda d: min(4e-3, 2e-3 * (512 / d) ** 0.5)   # peak learning rate ∝ 1/√d: tried in the pilot
LR_RULE = lambda d: min(4e-3, 2e-3 * 512 / d)               # ∝ 1/d: what the pilot supported; used for all runs


# ============================================================================ 2. The model (nanoGPT, no biases)
class Block(nn.Module):                            # pre-norm transformer block, as in GPT-2
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d, bias=False), nn.LayerNorm(d, bias=False)
        self.qkv = nn.Linear(d, 3 * d, bias=False)            # W_Q, W_K, W_V side by side: 3 d^2
        self.proj = nn.Linear(d, d, bias=False)               # W_O: d^2
        self.up = nn.Linear(d, 4 * d, bias=False)             # MLP: 4 d^2
        self.down = nn.Linear(4 * d, d, bias=False)           # MLP: 4 d^2

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.heads, d // self.heads).transpose(1, 3).unbind(2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, d))
        return x + self.down(F.gelu(self.up(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self, d, layers):
        super().__init__()
        self.d, self.layers = d, layers
        self.wte, self.wpe = nn.Embedding(V, d), nn.Embedding(CTX, d)    # token and position embeddings
        self.blocks = nn.ModuleList(Block(d, max(1, d // 64)) for _ in range(layers))
        self.ln_f = nn.LayerNorm(d, bias=False)
        for name, p in self.named_parameters():                       # GPT-2 initialization
            if p.dim() == 2:
                std = 0.02 / math.sqrt(2 * layers) if name.endswith(("proj.weight", "down.weight")) else 0.02
                nn.init.normal_(p, std=std)

    def forward(self, idx):
        x = self.wte(idx) + self.wpe(torch.arange(idx.shape[1], device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.ln_f(x) @ self.wte.weight.T                        # tied: output matrix = token embedding

    def count(self):
        total = sum(p.numel() for p in self.parameters())              # N as Chinchilla counts it
        emb = self.wte.weight.numel() + self.wpe.weight.numel()
        return total, total - emb                                       # (all, non-embedding as in Kaplan)


def n_params(size):                                # the same count by formula: V d + T d + L (12 d^2 + 2 d) + d
    d, L = SIZES[size]
    return V * d + CTX * d + L * (12 * d * d + 2 * d) + d


# ============================================================================ 3. Data (GPT-2 tokens on the GPU)
def load_tokens(path, device):                     # whole file on the GPU (uint16 stored as int16)
    arr = np.fromfile(path, dtype=np.uint16).view(np.int16)
    return torch.from_numpy(arr).to(device)


def get_batch(data, windows, device):              # windows: start positions of BATCH sequences
    idx = windows[:, None] + torch.arange(CTX + 1, device=device)
    chunk = data[idx].to(torch.int64) & 0xFFFF     # back to token ids 0..50256
    return chunk[:, :-1], chunk[:, 1:]


@torch.no_grad()
def evaluate(model, val, n_seq):                   # mean cross-entropy (nats per token) on held-out text
    model.eval()
    total, starts = 0.0, torch.arange(n_seq, device=val.device) * CTX
    for i in range(0, n_seq, 64):
        x, y = get_batch(val, starts[i:i + 64], val.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        total += F.cross_entropy(logits.float().view(-1, V), y.reshape(-1), reduction="sum").item()
    model.train()
    return total / (n_seq * CTX)


# ============================================================================ 4. One training run
def train(size, tokens, lr, data, val, seed=0, n_log=40):
    """AdamW, warmup then cosine decay to 10% over exactly `tokens` training tokens; logs a loss curve."""
    torch.manual_seed(seed)
    dev = data.device
    model = GPT(*SIZES[size]).to(dev)
    n_all, n_nonemb = model.count()
    steps = max(1, round(tokens / TOKENS_PER_STEP))
    warmup = max(1, min(200, steps // 10))
    decay = [p for p in model.parameters() if p.dim() == 2]
    other = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": other, "weight_decay": 0.0}],
                            lr=lr, betas=(0.9, 0.95), fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warmup) *
                                              (0.1 + 0.45 * (1 + math.cos(math.pi * min(1, s / steps)))))
    g = torch.Generator(device="cpu").manual_seed(seed)                # seed 0: the same data order for every size
    n_windows = (len(data) - 1) // CTX
    order = torch.randperm(n_windows, generator=g)[:steps * BATCH].to(dev) * CTX
    loss_fn = torch.compile(lambda x, y: F.cross_entropy(model(x).float().view(-1, V), y.reshape(-1)))
    log_at = sorted({int(round(x)) for x in np.geomspace(20, steps, n_log)} | {steps})
    curve, t0 = [], time.time()
    for s in range(steps):
        x, y = get_batch(data, order[s * BATCH:(s + 1) * BATCH], dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = loss_fn(x, y)                                       # compiled: fused softmax
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if s + 1 in log_at:
            curve.append([s + 1, (s + 1) * TOKENS_PER_STEP, round(loss.item(), 4), round(evaluate(model, val, 512), 4)])
    secs = time.time() - t0
    D = steps * TOKENS_PER_STEP
    return {"size": size, "d": model.d, "L": model.layers, "N": n_all, "N_nonemb": n_nonemb, "D": D,
            "C": 6 * n_all * D, "steps": steps, "lr": lr, "seed": seed, "loss": curve[-1][3], "curve": curve,
            "seconds": round(secs, 1), "tokens_per_s": round(D / secs), "gpu": torch.cuda.get_device_name()}


def memory(size, data):
    """GPU memory of one training step: weights + gradients + Adam states, then the peak with activations."""
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()                                # the token data already on the GPU
    model = GPT(*SIZES[size]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)
    x, y = get_batch(data, torch.arange(BATCH, device="cuda") * CTX, "cuda")
    for _ in range(2):                                                  # step 1 creates the Adam states
        torch.cuda.reset_peak_memory_stats()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(model(x).float().view(-1, V), y.reshape(-1))
        loss.backward()
        opt.step()
        states = torch.cuda.memory_allocated() - base                  # weights, gradients, Adam m and v
        opt.zero_grad(set_to_none=False)
    return {"size": size, "N": model.count()[0], "states": states, "peak": torch.cuda.max_memory_allocated() - base}


# ============================================================================ 5. The runs
def lr_for(size):
    return LR_RULE(SIZES[size][0])


def plan(group):
    runs = []                                      # (name, size, tokens, lr, seed)
    if group == "pilot":
        for size in ("S1", "S3", "S6", "S8"):
            for f in (0.5, 1, 2):                  # half, equal to and twice the first guess
                lr = f * FIRST_GUESS(SIZES[size][0]) if size != "S8" else f * lr_for(size)
                runs.append((f"pilot_{size}_x{f:g}", size, 1e16 / (6 * n_params(size)), lr, 0))
    if group in ("iso", "seeds"):
        for C in BUDGETS if group == "iso" else [1e16]:
            for size in SIZES:
                D = C / (6 * n_params(size))       # the budget fixes the tokens: D = C / 6N
                if D / n_params(size) < 1 or D / n_params(size) > 300 or D / TOKENS_PER_STEP < 300:
                    continue                       # skip models far too small or far too large for C
                for seed in ((0,) if group == "iso" else (1, 2)):
                    runs.append((f"iso_{C:.0e}_{size}_s{seed}", size, D, lr_for(size), seed))
    if group == "ld":                              # loss vs data at one size
        for D in (2.5e7, 5e7, 1e8, 2e8, 4e8, 8e8, 1.6e9):
            runs.append((f"ld_S3_{D:.0e}", "S3", D, lr_for("S3"), 0))
    if group == "ln":                              # loss vs size at one large data amount
        for size in ("S0", "S1", "S2", "S3", "S4", "S5", "S6"):
            runs.append((f"ln_{size}_8e8", size, 8e8, lr_for(size), 0))
    return runs


# ============================================================================ 6. The fits (numpy; scipy for approach 3)
def power_law(xs, ys):
    """y = k x^a: a straight line in log-log space, fitted by least squares. Returns (k, a)."""
    a, lnk = np.polyfit(np.log(xs), np.log(ys), 1)
    return math.exp(lnk), a


def parabola_min(xs, ys):
    """IsoFLOP valley (Chinchilla's approach 2): fit y = a u^2 + b u + c in u = ln x; the minimum is at u = -b / 2a."""
    a, b, c = np.polyfit(np.log(xs), ys, 2)
    assert a > 0, "the points do not form a valley"
    return math.exp(-b / (2 * a)), c - b * b / (4 * a), (a, b, c)


def chinchilla_fit(N, D, L):
    """Approach 3: L(N, D) = E + A / N^alpha + B / D^beta, Huber loss on log L (delta 1e-3), as Hoffmann et al."""
    from scipy.optimize import minimize
    from scipy.special import logsumexp
    N, D, L = map(np.asarray, (N, D, L))

    def obj(p):                                    # p = (ln A, ln B, ln E, alpha, beta)
        pred = logsumexp([p[0] - p[3] * np.log(N), p[1] - p[4] * np.log(D), np.full(len(N), p[2])], axis=0)
        r = pred - np.log(L)
        return np.sum(np.where(np.abs(r) < 1e-3, 0.5 * r * r, 1e-3 * (np.abs(r) - 0.5e-3)))
    best = min((minimize(obj, p0, method="L-BFGS-B") for p0 in
                [(a, b, e, al, be) for a in (0, 5, 10) for b in (0, 5, 10) for e in (-1, 0.5, 1)
                 for al in (0.2, 0.5) for be in (0.2, 0.5)]), key=lambda r: r.fun)
    lnA, lnB, lnE, al, be = best.x
    return {"E": math.exp(lnE), "A": math.exp(lnA), "B": math.exp(lnB), "alpha": al, "beta": be}


def fit_all(runs):
    iso = [r for r in runs if r["name"].startswith("iso_") and r["seed"] == 0]
    out = {"valleys": []}
    for C in BUDGETS:
        rs = sorted([r for r in iso if abs(r["C"] / C - 1) < 0.02], key=lambda r: r["N"])
        if len(rs) < 3:
            continue                               # too few sizes finished for this budget
        best = min(range(len(rs)), key=lambda i: rs[i]["loss"])
        if best in (0, len(rs) - 1):
            continue                               # the lowest point is at an end: the valley is not bracketed
        near = rs[max(0, best - 2):best + 3]       # fit near the lowest point (the curves are lopsided)
        n_opt, l_opt, _ = parabola_min([r["N"] for r in near], [r["loss"] for r in near])
        out["valleys"].append({"C": C, "N_opt": n_opt, "D_opt": C / (6 * n_opt), "loss": l_opt})
    v = out["valleys"]
    if len(v) < 2:
        return out                                 # one valley gives no exponent
    out["a"] = power_law([x["C"] for x in v], [x["N_opt"] for x in v])[1]     # N_opt ~ C^a
    out["b"] = power_law([x["C"] for x in v], [x["D_opt"] for x in v])[1]     # D_opt ~ C^b
    out["approach3"] = chinchilla_fit([r["N"] for r in iso], [r["D"] for r in iso], [r["loss"] for r in iso])
    return out


if __name__ == "__main__":
    group = sys.argv[1]
    if group == "fit":
        runs = [json.load(open(f"out/runs/{f}")) for f in sorted(os.listdir("out/runs"))]
        print(json.dumps(fit_all(runs), indent=1))
        sys.exit()
    os.makedirs("out/runs", exist_ok=True)
    dev = "cuda"
    data, val = load_tokens("data/train.bin", dev), load_tokens("data/val.bin", dev)
    if group == "mem":
        json.dump([memory(s, data) for s in SIZES], open("out/memory.json", "w"), indent=1)
        sys.exit()
    for name, size, D, lr, seed in plan(group):
        path = f"out/runs/{name}.json"
        if os.path.exists(path):
            continue
        r = train(size, D, lr, data, val, seed)
        r["name"] = name
        json.dump(r, open(path, "w"))
        print(f"{name}: N {r['N'] / 1e6:.2f}M  D {r['D'] / 1e6:.0f}M  loss {r['loss']:.4f}  {r['seconds']:.0f} s"
              f"  {r['tokens_per_s'] / 1e3:.0f}k tok/s  {r['C'] / r['seconds'] / 1e12:.1f} TFLOP/s", flush=True)

# prepare_tokens.py · Copyright (c) 2026 Alireza Bayat Makou · SPDX-License-Identifier: MIT
# License text: https://github.com/alirezabayatmk/language-modeling/blob/main/LICENSE-CODE · Simulation: https://alirezabayatmk.github.io/language-modeling/scaling-a-transformer/
"""Tokenize FineWeb-Edu (sample-10BT) with the GPT-2 BPE tokenizer into flat uint16 files.

train: shards 000-002 (about 2.1 billion tokens), val: the first 20 million tokens of shard 013 (a different shard).
Documents are separated by GPT-2's end-of-text token 50256, as in GPT-2's own training data.
Run once (needs internet for the first download):  python prepare_tokens.py OUTDIR
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

OUT = sys.argv[1] if len(sys.argv) > 1 else "data"
os.makedirs(OUT, exist_ok=True)
EOT = 50256
tok = None


def encode(texts):
    global tok
    if tok is None:
        tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
    ids = tok(texts, add_special_tokens=False)["input_ids"]
    return np.concatenate([np.array(x + [EOT], dtype=np.uint16) for x in ids])


def tokenize_shard(name, limit=None):
    path = hf_hub_download("HuggingFaceFW/fineweb-edu", f"sample/10BT/{name}.parquet", repo_type="dataset")
    texts = pq.read_table(path, columns=["text"]).column("text").to_pylist()
    chunks = [texts[i:i + 2000] for i in range(0, len(texts), 2000)]
    out, n = [], 0
    with Pool(10) as pool:
        for arr in pool.imap(encode, chunks):
            out.append(arr)
            n += len(arr)
            if limit and n >= limit:
                break
    arr = np.concatenate(out)
    n_bytes = sum(len(t.encode("utf-8")) for t in texts)
    return (arr[:limit] if limit else arr), len(texts), n_bytes


t0 = time.time()
val, docs, nb = tokenize_shard("013_00000", limit=20_000_000)
val.tofile(os.path.join(OUT, "val.bin"))
print(f"val: {len(val):,} tokens ({time.time() - t0:.0f} s)", flush=True)
with open(os.path.join(OUT, "train.bin"), "wb") as f:
    total, total_docs, total_bytes = 0, 0, 0
    for name in ("000_00000", "001_00000", "002_00000"):
        arr, docs, nb = tokenize_shard(name)
        arr.tofile(f)
        total, total_docs, total_bytes = total + len(arr), total_docs + docs, total_bytes + nb
        print(f"train shard {name}: {len(arr):,} tokens, {docs:,} documents, {nb / len(arr):.2f} bytes/token"
              f" ({time.time() - t0:.0f} s)", flush=True)
print(f"train: {total:,} tokens, {total_docs:,} documents, {total_bytes:,} bytes,"
      f" {total_bytes / total:.3f} bytes per token; {time.time() - t0:.0f} s", flush=True)

# Language Modeling

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24409642.svg)](https://doi.org/10.5281/zenodo.24409642)

Interactive simulations and short, runnable code on how language models work, by Alireza Bayat Makou.

**Website:** https://alirezabayatmk.github.io/language-modeling/

| Piece | What it is |
|---|---|
| [Scaling a Transformer](https://alirezabayatmk.github.io/language-modeling/scaling-a-transformer/) | A 52-slide interactive simulation of one question, what to train with 100 A100 GPUs for 30 days: parameters, FLOPs, memory and parallelism, then 61 real training runs of nine GPT-2-shaped sizes on FineWeb-Edu, IsoFLOP curves, power laws, Kaplan against Chinchilla, and the answer. The runs and fits come from [`scaling_runs.py`](scaling-a-transformer/scaling_runs.py); the results of all runs are in [`out/`](scaling-a-transformer/out/). |
| [Mixture of Experts](https://alirezabayatmk.github.io/language-modeling/mixture-of-experts/) | A 187-slide interactive simulation of a tiny mixture-of-experts language model built like OLMoE: a top-2 router over 8 experts, load balancing and the router z-loss, backpropagation and AdamW, training, expert specialization, and the cost in weights, FLOPs and memory. Every number in the worked example comes from [`tiny_moe.py`](mixture-of-experts/tiny_moe.py). |
| [Understanding T5](https://alirezabayatmk.github.io/language-modeling/understanding-t5/) | A 182-slide interactive simulation of a tiny T5: a SentencePiece unigram tokenizer, span corruption, relative position buckets, the encoder, the decoder with cross-attention, backpropagation and AdamW, greedy decoding, and fine-tuning for closed-book questions. Every number comes from [`tiny_t5.py`](understanding-t5/tiny_t5.py). |
| [Understanding BERT](https://alirezabayatmk.github.io/language-modeling/understanding-bert/) | A 115-slide interactive simulation of a tiny BERT: WordPiece, segments, bidirectional attention, masked language modeling and next-sentence prediction, backpropagation and AdamW, fine-tuning a classifier, and sentence vectors. Every number comes from [`tiny_bert.py`](understanding-bert/tiny_bert.py). |
| [Named Entity Recognition Before Neural Networks](https://alirezabayatmk.github.io/language-modeling/named-entity-recognition/) | A 36-slide interactive simulation of rules, a gazetteer, an HMM with Viterbi, a token classifier and a CRF on CoNLL-2003, scored at the entity level. Every number comes from [`classic_ner.py`](named-entity-recognition/classic_ner.py). |
| [Training a Transformer](https://alirezabayatmk.github.io/language-modeling/training-a-transformer/) | A 93-slide interactive simulation of one training run of a tiny GPT: tokenizer, embeddings, attention, MLP, loss, backpropagation, AdamW updates and sampling. Every number comes from [`tiny_gpt.py`](training-a-transformer/tiny_gpt.py). |

## Run the code

```bash
pip install torch
python training-a-transformer/tiny_gpt.py   # CPU only, about 20 s on a laptop
python understanding-bert/tiny_bert.py       # CPU only, about a minute
python understanding-t5/tiny_t5.py           # CPU only, about 5 minutes (also: pip install sentencepiece)
python mixture-of-experts/tiny_moe.py        # CPU only, about 40 s (also: pip install regex)
cd scaling-a-transformer && python scaling_runs.py fit && cd ..   # the fits, from the 61 runs in out/runs/: seconds on a CPU
pip install datasets scikit-learn sklearn-crfsuite numpy
python named-entity-recognition/classic_ner.py   # about 2 minutes; downloads CoNLL-2003 from the Hugging Face Hub
```

Each script reproduces the numbers shown in its simulation. CoNLL-2003 is not part of this repository; it is downloaded at run time and is subject to its own terms of use.

To repeat the scaling runs themselves (a GPU; about 8.5 hours on one A100 for all 61): `python prepare_tokens.py data` downloads and tokenizes part of [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (needs `pyarrow huggingface_hub transformers`), then `python scaling_runs.py pilot`, `iso`, `seeds`, `ld`, `ln` and `mem`, from `scaling-a-transformer/`. Finished runs in `out/runs/` are skipped, so delete them first.

## License

- Content (text, simulations, figures and their interface): [CC BY-NC-SA 4.0](LICENSE).
- Code (`*.py`): [MIT](LICENSE-CODE).

Copyright, which license covers which files, and third-party attributions: see [NOTICE](NOTICE).

## Citation

See [CITATION.cff](CITATION.cff) (GitHub shows a "Cite this repository" button), or:

```bibtex
@misc{bayatmakou2026trainingtransformer,
  author = {Bayat Makou, Alireza},
  title  = {Training a Transformer: An Interactive Simulation},
  year   = {2026},
  doi    = {10.5281/zenodo.24409642},
  url    = {https://alirezabayatmk.github.io/language-modeling/training-a-transformer/}
}
```

## Credits

- The GPT model and its training loop (Training a Transformer, Scaling a Transformer) build on [nanoGPT](https://github.com/karpathy/nanoGPT) by Andrej Karpathy (MIT License).
- The simulation's interface was built with the help of Claude (Anthropic).

## About this repository

The pages are built from private sources and committed here as self-contained HTML files; there is no build step.
GitHub Pages serves the repository as it is (see `.github/workflows/pages.yml`).

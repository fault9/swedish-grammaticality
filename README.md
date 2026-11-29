# Swedish Grammaticality Scoring

A model that reads Swedish text and returns a score between 0 (ungrammatical) and 1 (well-formed Swedish).

> Work in progress. Model, dataset and paper links will be added here.

## Repository layout

```
predict.py            # submission entry point
evaluate.py           # organisers' evaluation script (unchanged)
data/                 # organisers' toy data: train.jsonl, test.jsonl, test_labels.jsonl
baselines/svr/        # organisers' starter baseline (ModernBERT-large embeddings + SVR)
src/grammaticality/   # library code: data generation, training, inference
scripts/              # command-line entry points for each pipeline step
tests/                # unit tests (pytest)
```

## Setup

Tested with Python 3.13 on Windows 11 and an NVIDIA RTX 3090 (CUDA 12.8 wheels).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128   # or .../whl/cpu
pip install -r requirements.txt
pip install -e .
```

## Baseline

```bash
python baselines/svr/train.py
python evaluate.py --repo baselines/svr
```

## Reproducing everything from scratch

To be documented as the pipeline is built: data download → cleaning → error generation → training → export.
All random seeds are fixed in code and all dependency versions are pinned in `requirements.txt`.

## Results so far

Toy test set (120 examples), RTX 3090, timing includes model loading:

| Model | Spearman | ROC-AUC | Samples/min |
|---|---|---|---|
| Starter baseline (ModernBERT-large mean-pool + SVR) | 0.528 | 0.783 | 636 |
| Fine-tuned ModernBERT-base (synthetic pairs + DaLAJ, BCE + ranking loss) | 0.818 | 0.966 | 885 |

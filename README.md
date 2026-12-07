# Swedish Grammaticality Scoring

Scores Swedish text from 0 (ungrammatical) to 1 (well-formed). A fine-tuned KB-BERT (125M parameters)
trained on synthetic errors and learner errors from DaLAJ-GED.

- Model: [fault9/swedish-grammaticality-kb-bert](https://huggingface.co/fault9/swedish-grammaticality-kb-bert)
- Data: [fault9/swedish-grammaticality-pairs](https://huggingface.co/datasets/fault9/swedish-grammaticality-pairs)

## Quick start

Python 3.12+. Install torch for your hardware first, then the rest:

```bash
python3.12 -m venv .venv    # or any python3.12+; 3.11 cannot install the pinned numpy/scipy
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128   # GPU, or .../whl/cpu
pip install -r requirements.txt

python predict.py --input data/test.jsonl --output scores.jsonl
python evaluate.py
```

The first run downloads the model (250 MB) from the Hugging Face Hub, pinned to an exact revision; later
runs use the local cache. A GPU is used if available, otherwise the CPU. No `pip install -e .` is needed.

Input lines are `{"id": ..., "text": "..."}` and output lines `{"id": ..., "score": float}`.

## Results

Toy test set (120 texts), measured with `evaluate.py` including model loading, with the model already
in the local cache. `evaluate.py` times the whole `predict.py` run, so a first run adds the 250 MB
download from the Hugging Face Hub. RTX 3090, Intel Core i7-9700K, Windows 11.

| Model | Spearman | ROC-AUC | Texts/min |
|---|---|---|---|
| Starter baseline (ModernBERT-large + SVR) | 0.528 | 0.783 | 636 |
| KB-BERT, this repo (GPU, bfloat16) | 0.868 | 0.996 | 1,800 |
| KB-BERT, this repo (CPU, float32) | 0.864 | 0.996 | 1,280 |

## Reproducing the model

```bash
pip install -r requirements-train.txt
pip install -e .
pytest
```

The training data used for the submitted model is on the Hub; to train on it directly:

```bash
hf download fault9/swedish-grammaticality-pairs --repo-type dataset --local-dir data/generated
python scripts/train.py --model KBLab/bert-base-swedish-cased --seed 14 --out checkpoints/kb-bert
python predict.py --model checkpoints/kb-bert/best --input data/test.jsonl --output scores.jsonl
```

Training takes about 10 minutes on an RTX 3090. All seeds are fixed, and exact versions are in
`requirements-lock.txt`.

To rebuild the data from the raw sources instead (FinePDFs, Wikipedia, Tatoeba, DaLAJ-GED):

```bash
python scripts/build_clean_corpus.py      # 100,000 clean passages  -> data/generated/clean.jsonl
python scripts/build_pairs.py             # inject synthetic errors -> data/generated/pairs.jsonl
python scripts/build_training_set.py      # train / validation / test_dalaj splits
```

The published data was built at commit `d856cd3`. Later commits changed the generator and the PDF
filter, so run `git checkout d856cd3` first to rebuild it exactly.

## Other scripts

| Script | Purpose |
|---|---|
| `scripts/calibrate_error_weights.py` | fit the error rules' sampling weights to the toy error mix |
| `scripts/compare_error_mix.py` | compare the error types in the toy data and DaLAJ-GED |
| `scripts/compare_checkpoints.py` | evaluate checkpoints on toy train, DaLAJ-GED and ScaLA-sv |
| `scripts/relabel_by_severity.py`, `scripts/evaluate_severity.py` | error-severity label experiment |
| `scripts/publish_to_hub.py` | upload model and data to the Hugging Face Hub |
| `baselines/svr/` | the organisers' starter baseline: `python baselines/svr/train.py`, then `python evaluate.py --repo baselines/svr` |

## Layout

```
predict.py            submission entry point
evaluate.py           organisers' evaluation script (unchanged)
data/                 organisers' toy data
src/grammaticality/   library: text cleaning, error generation, training model, fast inference
scripts/              pipeline and analysis entry points
tests/                unit tests
hub/                  model and dataset cards
baselines/svr/        organisers' starter baseline
analysis/             manual audit of 100 generated pairs
```

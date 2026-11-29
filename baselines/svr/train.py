"""Starter baseline from the assignment: mean-pooled ModernBERT-large embeddings + SVR.

Kept unchanged apart from file paths, so it can be evaluated with
    python evaluate.py --repo baselines/svr
"""

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from transformers import set_seed

from predict import embed, load_encoder

SEED = 0
HERE = Path(__file__).resolve().parent
TRAIN_FILE = HERE.parents[1] / "data" / "train.jsonl"

set_seed(SEED)  # seeds python, numpy and torch

rows = [json.loads(line) for line in open(TRAIN_FILE, encoding="utf-8")]
tok, model = load_encoder()
X = embed([r["text"] for r in rows], tok, model)
y = np.array([r["score"] for r in rows])

regressor = make_pipeline(StandardScaler(), SVR(C=1.0)).fit(X, y)
joblib.dump(regressor, HERE / "svr.joblib")
print(f"Trained on {len(rows)} examples and saved {HERE / 'svr.joblib'}")

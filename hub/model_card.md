---
language: sv
license: apache-2.0
base_model: KBLab/bert-base-swedish-cased
pipeline_tag: text-classification
datasets:
  - {dataset_id}
tags:
  - grammaticality
  - grammatical-error-detection
  - swedish
---

# Swedish grammaticality scorer (KB-BERT)

Reads Swedish text and returns a score between 0 (ungrammatical) and 1 (well-formed Swedish).
Fine-tuned from [KBLab/bert-base-swedish-cased](https://huggingface.co/KBLab/bert-base-swedish-cased)
(125M parameters) with a single-logit head; score = `sigmoid(logit)`.

Code, training recipe and paper: {github_url}

## Usage

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("{model_id}")
model = AutoModelForSequenceClassification.from_pretrained("{model_id}").eval()
texts = ["Kommunen har beslutat att bygga en ny förskola.", "Igår jag gick till affären."]
with torch.inference_mode():
    enc = tokenizer(texts, padding=True, truncation=True, max_length=192, return_tensors="pt")
    scores = torch.sigmoid(model(**enc).logits.squeeze(-1))
```

The repository's `predict.py` runs the same model without importing transformers' model code,
which makes start-up about twice as fast.

## Training

Data: [{dataset_id}](https://huggingface.co/datasets/{dataset_id}): 121,384 texts in
60,692 pairs of a grammatical text and a copy with 1–3 errors. Clean text comes from FinePDFs,
Swedish Wikipedia and Tatoeba, with errors injected by 17 rules over spaCy parses; real learner
errors come from DaLAJ-GED (Superlim 2). Loss: binary cross-entropy against a soft score plus a
pairwise ranking loss between each clean text and its copy with errors. 2 epochs, AdamW, lr 3e-5,
32 pairs per batch, seed 14. The checkpoint with the best Spearman + ROC-AUC on the organisers'
toy training set was kept. Weights are stored in bfloat16.

## Results

| Set | Spearman | ROC-AUC |
|---|---|---|
| Toy test (120 texts, organisers' `evaluate.py`) | 0.868 | 0.996 |
| DaLAJ-GED test (2,732 texts, real learner errors) | 0.539 | 0.811 |

Over seeds 13–15 the same recipe gives 0.848 ± 0.003 Spearman on the toy training set and
0.524 ± 0.016 on DaLAJ-GED test.

## Limitations

- Trained on the error types annotated in the organisers' toy data plus DaLAJ learner errors;
  word-choice errors, calques, missing words and tense sequence are covered only through DaLAJ.
- Spelling errors are not penalised (*byga* for *bygga* scores as grammatical).
- Texts longer than 192 tokens are truncated.
- Scores follow the toy data's scale (clean ≈ 0.95, one error ≈ 0.4) and are best used for ranking.

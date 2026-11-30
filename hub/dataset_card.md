---
language: sv
license: cc-by-sa-4.0
task_categories:
  - text-classification
pretty_name: Swedish grammaticality pairs
size_categories:
  - 100K<n<1M
configs:
  - config_name: default
    data_files:
      - split: train
        path: train.jsonl
      - split: validation
        path: validation.jsonl
      - split: test_dalaj
        path: test_dalaj.jsonl
  - config_name: clean
    data_files:
      - split: train
        path: clean.jsonl
---

# Swedish grammaticality pairs

Training data for [{model_id}](https://huggingface.co/{model_id}), a model that scores
Swedish text from 0 (ungrammatical) to 1 (well-formed). Built by the pipeline in {github_url}.

## Configs

**default**: pairs of a grammatical text and a copy with errors.

| Split | Texts | Contents |
|---|---|---|
| train | 121,384 | synthetic pairs (FinePDFs, Wikipedia, Tatoeba) + DaLAJ-GED train pairs |
| validation | 4,962 | held-out synthetic pairs + DaLAJ-GED dev pairs |
| test_dalaj | 2,732 | DaLAJ-GED test pairs (real learner errors) |

**clean**: the 100,000 clean passages the synthetic errors were injected into
(40,000 FinePDFs, 30,000 Wikipedia, 30,000 Tatoeba). It includes the exact Tatoeba snapshot used,
so the pairs can be rebuilt with `scripts/build_pairs.py` even after Tatoeba changes.

## Fields

- `id`, `text`
- `score`: 0.95 for clean text, 0.39 / 0.23 / 0.09 for 1 / 2 / 3 errors (the organisers' toy data's
  mean score per error count)
- `label`: `good` or `poor`
- `errors`: error types in a poor text, e.g. `["wrong verb form"]`; DaLAJ errors are
  `learner error (<category>)`
- `group`: shared by a clean text and its copy with errors
- `source` and `license`: the text's origin and license

## How it was made

1. Clean text: strict filtering of FinePDFs (`swe_Latn`), Swedish Wikipedia (`20231101.sv`) and
   Tatoeba: no tables, headings, form fields, bot-generated stubs or hyphenation artefacts; at most
   three passages per document; exact duplicates removed. Sources are pinned to dataset revisions.
2. Errors: each passage is parsed with spaCy `sv_core_news_sm` and 1–3 errors (77 / 20 / 3 %) are
   injected by 17 rules (verb form, agreement, definiteness, gender, V2 and other word order,
   pronoun case, prepositions, split compounds, and more). Rule weights are calibrated so the
   error mix matches the toy data's annotated errors.
3. Training set: synthetic pairs resampled to the toy data's length distribution, plus DaLAJ-GED
   pairs with morphological, syntactic and word-choice learner errors (spelling and punctuation
   errors are left out).

The organisers' toy data is not included.

## Licenses and attribution

Each row carries its source's license. The collection as a whole is released under CC BY-SA 4.0
(required by the Wikipedia text).

- FinePDFs, Hugging Face (ODC-By 1.0; subject to Common Crawl's terms of use)
- Swedish Wikipedia, Wikimedia Foundation (CC BY-SA 4.0)
- Tatoeba, tatoeba.org (CC BY 2.0 FR)
- DaLAJ-GED, Superlim 2, Språkbanken Text (CC BY 4.0), derived from the SweLL learner corpus

"""Step 2 of the data pipeline: inject grammatical errors into a copy of every clean passage.

    python scripts/build_pairs.py --clean data/generated/clean.jsonl --out data/generated/pairs.jsonl

Output rows follow the toy data format: {"id", "text", "score", "label", "errors", "group",
"source", "license"}. A clean passage and its copy with errors share a `group`, so splits can
keep them together. Passages where no error rule applies are kept as clean-only rows.
"""

import argparse
import random
from collections import Counter
from pathlib import Path

import spacy

from grammaticality.error_generation import ERROR_COUNT_WEIGHTS, SCORE_BY_ERRORS, Lexicon, inject_errors
from grammaticality.io import read_jsonl, write_jsonl

REPO = Path(__file__).resolve().parents[1]
SPACY_MODEL = "sv_core_news_sm"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--clean", type=Path, default=REPO / "data/generated/clean.jsonl")
    parser.add_argument("--out", type=Path, default=REPO / "data/generated/pairs.jsonl")
    parser.add_argument("--limit", type=int, default=None, help="only use the first N passages")
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    clean = read_jsonl(args.clean)[:args.limit]
    texts = [r["text"] for r in clean]
    nlp = spacy.load(SPACY_MODEL, disable=["ner"])

    print(f"Building lexicon from {len(texts)} passages ...")
    lexicon = Lexicon()
    for doc in nlp.pipe(texts, batch_size=512):
        lexicon.add(doc)

    print("Injecting errors ...")
    rows, error_counts, n_with_errors = [], Counter(), 0
    for row, doc in zip(clean, nlp.pipe(texts, batch_size=512)):
        meta = {"group": row["id"], "source": row["source"], "license": row["license"]}
        rows.append({"id": row["id"], "text": row["text"], "score": SCORE_BY_ERRORS[0],
                     "label": "good", "errors": [], **meta})
        # Seeded per passage, so results do not depend on corpus order or --limit.
        rng = random.Random(f"{args.seed}:{row['id']}")
        n_errors = rng.choices(list(ERROR_COUNT_WEIGHTS), weights=list(ERROR_COUNT_WEIGHTS.values()))[0]
        if (result := inject_errors(doc, lexicon, rng, n_errors)) is None:
            continue
        text, errors = result
        rows.append({"id": f"{row['id']}-c", "text": text, "score": SCORE_BY_ERRORS[len(errors)],
                     "label": "poor", "errors": errors, **meta})
        error_counts.update(errors)
        n_with_errors += 1

    write_jsonl(args.out, rows)
    print(f"Wrote {len(rows)} rows to {args.out}: {len(clean)} clean, {n_with_errors} with errors "
          f"({n_with_errors / len(clean):.0%} of passages)")
    for error, count in error_counts.most_common():
        print(f"  {count:6d}  {error}")


if __name__ == "__main__":
    main()

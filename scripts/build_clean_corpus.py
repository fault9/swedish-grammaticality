"""Step 1 of the data pipeline: build a corpus of clean, grammatical Swedish passages.

    python scripts/build_clean_corpus.py --out data/generated/clean.jsonl

Each output row: {"id", "text", "source", "license", "doc_id"}. Passages are 1-3 sentences,
at most --max-per-doc per document (for topic diversity), exact duplicates and anything
overlapping the organisers' toy data are removed.
"""

import argparse
import random
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from grammaticality.io import iter_jsonl, write_jsonl
from grammaticality.sources import (FINEPDFS, TATOEBA, WIKIPEDIA, Document, Source,
                                    iter_finepdfs, iter_tatoeba, iter_wikipedia)
from grammaticality.text import clean_paragraph_sentences, dedup_key, sample_passage

REPO = Path(__file__).resolve().parents[1]


def passages_from(docs: Iterator[Document], quota: int, max_per_doc: int, rng: random.Random,
                  seen: set[str]) -> Iterator[tuple[str, str]]:
    """Yield up to `quota` new (doc_id, passage) pairs, updating `seen` with their dedup keys."""
    produced = 0
    for doc in docs:
        clean = [s for p in doc.paragraphs if (s := clean_paragraph_sentences(p))]
        rng.shuffle(clean)
        for sentences in clean[:max_per_doc]:
            passage = sample_passage(sentences, rng)
            key = dedup_key(passage)
            if key in seen:
                continue
            seen.add(key)
            yield doc.doc_id, passage
            produced += 1
            if produced >= quota:
                return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=REPO / "data/generated/clean.jsonl")
    parser.add_argument("--finepdfs", type=int, default=40_000, help="passages from FinePDFs")
    parser.add_argument("--wikipedia", type=int, default=30_000, help="passages from Wikipedia")
    parser.add_argument("--tatoeba", type=int, default=30_000, help="sentences from Tatoeba")
    parser.add_argument("--max-per-doc", type=int, default=3)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    # Never train on anything that appears in the organisers' toy data (train or test).
    seen = {dedup_key(r["text"]) for name in ("train", "test") for r in iter_jsonl(REPO / f"data/{name}.jsonl")}

    plan: list[tuple[Source, Iterator[Document], int, int]] = [
        (FINEPDFS, iter_finepdfs(args.seed), args.finepdfs, args.max_per_doc),
        (WIKIPEDIA, iter_wikipedia(args.seed), args.wikipedia, args.max_per_doc),
        (TATOEBA, iter_tatoeba(REPO / "data/raw"), args.tatoeba, 1),
    ]
    rows, counts = [], Counter()
    for source, docs, quota, max_per_doc in plan:
        if source is TATOEBA:  # small and ordered by id: shuffle all of it for a fair sample
            docs = list(docs)
            rng.shuffle(docs)
            docs = iter(docs)
        for doc_id, passage in passages_from(docs, quota, max_per_doc, rng, seen):
            rows.append({"id": f"{source.name}-{counts[source.name]:06d}", "text": passage,
                         "source": source.name, "license": source.license, "doc_id": doc_id})
            counts[source.name] += 1
        print(f"{source.name}: {counts[source.name]} passages")

    n = write_jsonl(args.out, rows)
    print(f"Wrote {n} passages to {args.out}")


if __name__ == "__main__":
    main()

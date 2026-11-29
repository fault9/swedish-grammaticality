"""Calibrate the error rules' sampling weights so the training set's error mix matches the toy data.

    python scripts/calibrate_error_weights.py

A rule's share of the final errors depends on how often it finds a place in a passage, on
which other rules compete for the same passage, and on the length resampling that comes after
error injection (short passages rarely allow a V2 violation). Rather than modelling all of
that, this script runs the generator on a sample of the clean corpus, measures the error mix
the way the training set is built (weighting passages by length bin like build_training_set.py),
and rescales each weight by target share / achieved share. A few rounds converge. Paste the
printed weights into ERROR_RULES in src/grammaticality/error_generation.py.
"""

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

import spacy

from grammaticality.error_generation import ERROR_COUNT_WEIGHTS, ERROR_RULES, ERROR_TARGETS, Lexicon, inject_errors
from grammaticality.io import read_jsonl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from build_pairs import SPACY_MODEL  # noqa: E402
from build_training_set import length_bin, target_length_shares  # noqa: E402


def error_mix(docs, rows, lexicon, weights, length_factor, seed) -> dict:
    """Length-weighted share of each rule among all injected errors."""
    fired = Counter()
    for row, doc in zip(rows, docs):
        rng = random.Random(f"{seed}:{row['id']}")  # same per-passage seeding as build_pairs.py
        n_errors = rng.choices(list(ERROR_COUNT_WEIGHTS), weights=list(ERROR_COUNT_WEIGHTS.values()))[0]
        used = []
        tracked = {_tracking(fn, used): w for fn, w in weights.items()}
        if inject_errors(doc, lexicon, rng, n_errors, rules=tracked) is not None:
            for fn in used:
                fired[fn] += length_factor[length_bin(row["text"])]
    total = sum(fired.values())
    return {fn: fired[fn] / total for fn in weights}


def _tracking(fn, used: list):
    def rule(draft, lexicon, rng):
        if (description := fn(draft, lexicon, rng)) is not None:
            used.append(fn)
        return description
    return rule


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--clean", type=Path, default=REPO / "data/generated/clean.jsonl")
    parser.add_argument("--sample", type=int, default=20_000, help="passages to inject errors into")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    clean = read_jsonl(args.clean)
    nlp = spacy.load(SPACY_MODEL, disable=["ner"])
    print(f"Building lexicon from {len(clean)} passages ...", flush=True)
    lexicon = Lexicon()
    for doc in nlp.pipe((r["text"] for r in clean), batch_size=512):
        lexicon.add(doc)

    rows = random.Random(args.seed).sample(clean, args.sample)
    docs = list(nlp.pipe((r["text"] for r in rows), batch_size=512))
    pool = Counter(length_bin(r["text"]) for r in rows)
    target_bins = target_length_shares(read_jsonl(REPO / "data/train.jsonl"))
    length_factor = {b: target_bins[b] / (pool[b] / len(rows)) if pool[b] else 0.0 for b in target_bins}

    total_target = sum(ERROR_TARGETS.values())
    target = {fn: t / total_target for fn, t in ERROR_TARGETS.items()}
    weights = dict(ERROR_RULES)
    for round_ in range(args.rounds + 1):
        mix = error_mix(docs, rows, lexicon, weights, length_factor, args.seed)
        gap = max(abs(mix[fn] - target[fn]) for fn in weights)
        print(f"round {round_}: largest gap to target {gap:.1%}", flush=True)
        if round_ == args.rounds:
            break
        weights = {fn: w * target[fn] / mix[fn] if mix[fn] else w * 2 for fn, w in weights.items()}

    print(f"\n{'rule':28s} {'target':>7s} {'achieved':>9s}")
    for fn in weights:
        print(f"{fn.__name__:28s} {target[fn]:7.1%} {mix[fn]:9.1%}")
    scale = 100 / max(weights.values())
    print("\nERROR_RULES = {")
    print("".join(f"    {fn.__name__}: {w * scale:.3g},\n" for fn, w in weights.items()) + "}")


if __name__ == "__main__":
    main()

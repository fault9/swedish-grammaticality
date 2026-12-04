"""Data sources: clean-text readers (each yields Documents made of candidate paragraphs),
DaLAJ-GED learner pairs and the ScaLA-sv test set.

Every source is pinned (dataset revision or snapshot) so the corpus can be rebuilt.
Tatoeba only publishes a rolling weekly export, so the published Hugging Face dataset
is the canonical snapshot for that source.
"""

import bz2
import csv
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from datasets import load_dataset


@dataclass(frozen=True)
class Source:
    name: str
    license: str
    description: str


FINEPDFS = Source("finepdfs", "ODC-By-1.0", "HuggingFaceFW/finepdfs swe_Latn: text extracted from PDFs")
WIKIPEDIA = Source("wikipedia", "CC-BY-SA-4.0", "wikimedia/wikipedia 20231101.sv")
TATOEBA = Source("tatoeba", "CC-BY-2.0-FR", "Tatoeba Swedish sentences (everyday, conversational)")

DALAJ = Source("dalaj", "CC-BY-4.0", "DaLAJ-GED (Superlim 2): real learner errors from SweLL, with corrections")

FINEPDFS_REVISION = "220bac3acbf07789502c621d2d33952f51ac7f86"
WIKIPEDIA_REVISION = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
SUPERLIM_REVISION = "e70516a7f2397b68e4f2bef3cb984944b1c670eb"
SCALA_REVISION = "aded78beae37445bf3917102d0b332049cfc8c99"
TATOEBA_URL = "https://downloads.tatoeba.org/exports/per_language/swe/swe_sentences.tsv.bz2"


@dataclass
class Document:
    doc_id: str
    paragraphs: list[str]


def iter_finepdfs(seed: int, min_lid_score: float = 0.9) -> Iterator[Document]:
    """Swedish PDFs extracted from embedded text (Docling). OCR output is skipped: OCR
    errors would end up labelled as grammatical text."""
    ds = load_dataset("HuggingFaceFW/finepdfs", "swe_Latn", split="train", streaming=True,
                      revision=FINEPDFS_REVISION)
    for row in ds.shuffle(seed=seed, buffer_size=2_000):
        if row["extractor"] != "docling" or row["full_doc_lid"] != "swe_Latn":
            continue
        if row["full_doc_lid_score"] < min_lid_score:
            continue
        # Docling separates paragraphs by blank lines; single newlines are line wraps.
        paragraphs = [p.replace("\n", " ") for p in row["text"].split("\n\n")]
        yield Document(f"finepdfs:{row['id']}", paragraphs)


def iter_wikipedia(seed: int, min_chars: int = 3_000) -> Iterator[Document]:
    """Swedish Wikipedia without bot-generated stubs and disambiguation pages.

    A large share of Swedish Wikipedia consists of templated stubs (species, places).
    These are short, so a length threshold removes most of them.
    """
    ds = load_dataset("wikimedia/wikipedia", "20231101.sv", split="train", streaming=True,
                      revision=WIKIPEDIA_REVISION)
    for row in ds.shuffle(seed=seed, buffer_size=10_000):
        text = row["text"]
        if len(text) < min_chars or "kan syfta på" in text[:300]:
            continue
        # One paragraph per line; section headings are their own (unpunctuated) lines,
        # so splitting on single newlines keeps them from merging into prose.
        yield Document(f"wikipedia:{row['id']}", text.split("\n"))


def iter_tatoeba(cache_dir: Path) -> Iterator[Document]:
    """Each Tatoeba sentence becomes its own one-paragraph document."""
    path = cache_dir / "tatoeba_swe_sentences.tsv.bz2"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(TATOEBA_URL, path)
    with bz2.open(path, "rt", encoding="utf-8") as f:
        for sentence_id, _lang, text in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            yield Document(f"tatoeba:{sentence_id}", [text])


# DaLAJ error categories: M morphology, S syntax/word order, L lexical choice,
# O orthography (spelling), P punctuation. A sentence with several types is labelled like "L, S";
# such combined labels are skipped by the category filter below (kept as is, so the published data
# can be rebuilt exactly).
DALAJ_GRAMMAR_CATEGORIES = frozenset("MSL")


@dataclass
class LearnerPair:
    pair_id: str
    incorrect: str
    correct: str
    error_label: str


def iter_dalaj_pairs(split: str, categories: frozenset[str] = DALAJ_GRAMMAR_CATEGORIES) -> Iterator[LearnerPair]:
    """DaLAJ-GED learner sentences paired with their own correction, so the pair differs only in
    the error (DaLAJ's correct sentences come from textbooks, a different style). By default,
    spelling and punctuation errors are skipped."""
    ds = load_dataset("sprakbanken-se/superlim-2", "dalaj-ged-superlim", split=split,
                      revision=SUPERLIM_REVISION)
    for i, row in enumerate(ds):
        meta = row["meta"]
        label = meta["error_label"]
        if row["label"] != 1 or not label or not set(label) <= categories:
            continue
        correct = _apply_correction(row["sentence"], meta["error_span"], meta["confusion_pair"])
        if correct and correct != row["sentence"]:
            yield LearnerPair(f"dalaj-{split}-{i:05d}", row["sentence"], correct, label)


def _apply_correction(sentence: str, span: dict, pair: dict) -> str | None:
    if span["start"] is None or pair["correction"] is None:
        return None
    start, stop = int(span["start"]), int(span["stop"])
    correction = pair["correction"]
    before, after = sentence[:start], sentence[stop:]
    if start == stop and correction:  # insertion of a missing word: "De alltid" -> "De var alltid"
        correction += " "
    return " ".join((before + correction + after).split())


def load_scala_test() -> list[dict]:
    """ScaLA-sv test set (evaluation only): 2,048 UD treebank sentences, half corrupted by deleting
    a word or swapping two neighbours."""
    ds = load_dataset("mteb/scala_sv_classification", split="test", revision=SCALA_REVISION)
    return [{"text": r["text"], "label": "good" if r["label"] == "correct" else "poor",
             "score": 1.0 if r["label"] == "correct" else 0.0, "corruption": r["corruption_type"]}
            for r in ds]

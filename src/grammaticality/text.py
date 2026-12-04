"""Turning raw documents into clean Swedish prose passages.

Raw sources (PDF extractions, Wikipedia dumps) contain tables, form fields, headings,
bot-generated stubs and line-break hyphenation. Everything kept is labelled grammatical,
so the filters are strict.
"""

import random
import re
from collections import Counter

# Abbreviations that end in a period but do not end a sentence.
_ABBREVIATIONS = {
    "t.ex", "bl.a", "m.m", "m.fl", "s.k", "d.v.s", "dvs", "osv", "o.s.v", "ca", "jfr", "resp",
    "fr.o.m", "t.o.m", "e.d", "o.d", "f.d", "f.n", "p.g.a", "pga", "kl", "nr", "st",
    "s", "sid", "kap", "inkl", "exkl", "tel", "e.kr", "f.kr", "mfl", "mm", "etc", "jr", "dr",
    "prof", "doc", "ung", "obs", "fig", "tab", "vol", "uppl", "red", "ev", "milj", "mdr",
}

# Candidate sentence boundary: ., ! or ? (optionally followed by a closing quote or bracket),
# then whitespace, then something that can start a sentence.
_BOUNDARY = re.compile(r"""([.!?]["'”»)]?)\s+(?=["'“«(]?[A-ZÅÄÖÉ0-9])""")

# PDF line-break hyphenation, e.g. "kom- munen". Legitimate Swedish ellipsis
# ("för- och nackdelar", "Tillsyns- och ansökningsavgifter") is followed by a conjunction.
_BROKEN_HYPHEN = re.compile(r"\w- (?!(?:och|eller|samt|till|som|men|respektive|resp\.)\b)[a-zåäö]")

_ALLOWED_PUNCT = set(".,!?:;-–—'\"”“»«()%/&+§")
_URL_OR_EMAIL = re.compile(r"https?://|www\.|\S+@\S+\.\w+")
_SWEDISH_LETTERS = re.compile(r"[A-Za-zÅÄÖåäöÉéÜü]")
_SENTENCE_END = re.compile(r"""[.!?]["'”»)]?$""")
# Letter-spaced PDF text, e.g. "rä t tigh e t e r": four single letters in a row (three would
# also catch abbreviations written without dots, "d v s", "p g a").
_SPACED_LETTERS = re.compile(r"(?:^|\s)[^\W\d]\s[^\W\d]\s[^\W\d]\s[^\W\d](?=\s|$)")


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text: str) -> list[str]:
    """Split Swedish text into sentences, without splitting after known abbreviations."""
    text = normalize_whitespace(text)
    sentences, start = [], 0
    for match in _BOUNDARY.finditer(text):
        candidate = text[start:match.end(1)]
        last_word = candidate.rsplit(" ", 1)[-1].rstrip(".!?\"'”»)").lower()
        if last_word in _ABBREVIATIONS or (len(last_word) == 1 and last_word.isalpha()):
            continue  # "t.ex. Stockholm", "Karl X. Gustav"
        sentences.append(candidate.strip())
        start = match.end()
    if start < len(text):
        sentences.append(text[start:].strip())
    return [s for s in sentences if s]


def is_clean_sentence(sentence: str, min_words: int = 2, max_words: int = 40) -> bool:
    """Heuristic check that a sentence is ordinary, complete Swedish prose."""
    words = sentence.split()
    if not min_words <= len(words) <= max_words:
        return False
    if not (sentence[0].isupper() or sentence[0] in "\"'“«") or not _SENTENCE_END.search(sentence):
        return False
    if any(ch in sentence for ch in "|_[]{}<>#*=•…\t") or "  " in sentence or ".." in sentence:
        return False  # tables, form fields, Markdown, bullets, truncation
    if _BROKEN_HYPHEN.search(sentence) or _URL_OR_EMAIL.search(sentence) or _SPACED_LETTERS.search(sentence):
        return False
    if any(not (ch.isalnum() or ch.isspace() or ch in _ALLOWED_PUNCT) for ch in sentence):
        return False  # soft hyphens (U+00AD), mojibake ("170A ¡ C"), symbols
    non_space = [ch for ch in sentence if not ch.isspace()]
    letters = sum(1 for ch in non_space if _SWEDISH_LETTERS.match(ch))
    digits = sum(ch.isdigit() for ch in non_space)
    if letters / len(non_space) < 0.85 or digits / len(non_space) > 0.05:
        return False
    all_caps = sum(1 for w in words if len(w) > 1 and w.isupper())
    return all_caps / len(words) <= 0.2  # headings and shouting


def clean_paragraph_sentences(paragraph: str) -> list[str] | None:
    """Sentences of a paragraph, or None if any sentence fails the prose check.

    Rejecting the whole paragraph (rather than single sentences) keeps multi-sentence
    passages contiguous and avoids keeping prose that sits next to extraction debris.
    """
    sentences = split_sentences(paragraph)
    if not sentences or not all(is_clean_sentence(s) for s in sentences):
        return None
    return sentences


def sample_passage(sentences: list[str], rng: random.Random,
                   length_weights: dict[int, float] | None = None) -> str:
    """Pick a window of 1, 2 or 3 consecutive sentences, matching the toy data's length mix."""
    weights = length_weights or {1: 0.7, 2: 0.2, 3: 0.1}
    options = [n for n in weights if n <= len(sentences)]
    n = rng.choices(options, weights=[weights[k] for k in options])[0]
    start = rng.randrange(len(sentences) - n + 1)
    return " ".join(sentences[start:start + n])


def dedup_key(text: str) -> str:
    """Normalised key for exact-duplicate removal (case, punctuation and spacing ignored)."""
    return re.sub(r"[^\wåäö]+", " ", text.lower()).strip()


# Upper edges (in words) of the length bins used to resample training data.
LENGTH_BINS = (5, 10, 15, 20, 30, 60, 10_000)
LONG_SHARE = 0.10  # extra share of 30-60 word texts, beyond the toy data (robustness)


def length_bin(text: str) -> int:
    n = len(text.split())
    return next(i for i, edge in enumerate(LENGTH_BINS) if n <= edge)


def target_length_shares(toy_rows: list[dict]) -> dict[int, float]:
    """Toy data's length distribution, with LONG_SHARE moved to the 30-60 word bin."""
    counts = Counter(length_bin(r["text"]) for r in toy_rows)
    shares = {b: (1 - LONG_SHARE) * counts[b] / len(toy_rows) for b in range(len(LENGTH_BINS))}
    shares[LENGTH_BINS.index(60)] += LONG_SHARE
    return shares

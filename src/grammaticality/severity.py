"""Target scores that depend on the type of error, not only on how many there are.

Three labelling schemes for a text with errors:

- ``count``: the toy data's mean score for the number of errors (SCORE_BY_ERRORS).
- ``gravity``: error-gravity literature (Burt and Kiparsky's global vs local errors): word-order
  errors, which disturb the clause, are labelled more severe than local errors such as inflection.
  Uses no toy scores; the two levels keep the mean single-error score at about 0.39.
- ``toy``: each type's mean score among single-error toy texts.

For ``gravity`` and ``toy``, a text's target is the count-based score shifted by the mean of its
errors' severities relative to 0.39, so the number of errors still dominates.
"""

import hashlib
import re
from collections import defaultdict
from statistics import mean

from grammaticality.error_generation import SCORE_BY_ERRORS

SINGLE = SCORE_BY_ERRORS[1]
GLOBAL_TYPES = {"verb-second word order violated", "adverb/negation placement",
                "word order in subordinate clause"}
GRAVITY = {"global": 0.31, "local": 0.41}
MIN_EXAMPLES = 3

# Toy error descriptions (free text) -> generator type names. The first match wins.
_TOY_PATTERNS = [
    (r"participle agreement", "participle agreement"),
    (r"compar|superlative", "periphrastic comparison"),
    (r"subordinate|indirect question", "word order in subordinate clause"),
    (r"\bv2\b|question word order", "verb-second word order violated"),
    (r"adverb (order|placement)|negation", "adverb/negation placement"),
    (r"agreement", "agreement error"),
    (r"definite", "wrong definite/indefinite form"),
    (r"gender", "wrong grammatical gender"),
    (r"pronoun|reflexive|de/dem|object form|subject form", "wrong pronoun form"),
    (r"preposition", "wrong or missing preposition"),
    (r"compound", "compound written as two words"),
    (r"plural", "wrong plural form"),
    (r"missing (formal )?subject", "missing subject"),
    (r"superfluous", "superfluous word"),
    (r"imperative", "infinitive instead of imperative"),
    (r"verb form|past tense|tense", "wrong verb form"),
]
# Error types the severity schemes know. Others, such as DaLAJ's learner errors and the v3 rule's
# "missing word", keep the count-based score.
GENERATOR_TYPES = {t for _, t in _TOY_PATTERNS}
ALIASES = {"over-regularised verb form": "wrong verb form"}  # not a separate toy type


def toy_error_types(description: str) -> list[str | None]:
    """Generator type for each ';'-separated error in a toy annotation (None if unmapped)."""
    types = []
    for part in description.split(";"):
        part = re.sub(r"\s*\(.*", "", part).strip().lower()
        if part:
            types.append(next((t for p, t in _TOY_PATTERNS if re.search(p, part)), None))
    return types


def toy_fold(group: str | int) -> int:
    """Stable 2-fold split of the toy training set by group."""
    return int(hashlib.md5(str(group).encode()).hexdigest(), 16) % 2


def toy_severity(toy_rows: list[dict]) -> dict[str, float]:
    """Mean score per error type among toy texts with exactly one (mapped) error."""
    scores = defaultdict(list)
    for row in toy_rows:
        if row["label"] == "poor" and row.get("error"):
            types = toy_error_types(row["error"])
            if len(types) == 1 and types[0] is not None:
                scores[types[0]].append(row["score"])
    return {t: mean(v) for t, v in scores.items() if len(v) >= MIN_EXAMPLES}


def target_score(errors: list[str], scheme: str, severity: dict[str, float] | None = None) -> float:
    """Target score for a text with the given error types under a labelling scheme.

    Types the scheme does not know (such as DaLAJ's learner errors) keep the count-based score.
    """
    if not errors:
        return SCORE_BY_ERRORS[0]
    errors = [ALIASES.get(e, e) for e in errors]
    base = SCORE_BY_ERRORS[min(len(errors), 3)]
    if scheme == "count":
        return base
    if scheme == "gravity":
        shifts = [GRAVITY["global" if e in GLOBAL_TYPES else "local"] - SINGLE
                  if e in GENERATOR_TYPES else 0.0 for e in errors]
    elif scheme == "toy":
        shifts = [severity[e] - SINGLE if e in severity else 0.0 for e in errors]
    else:
        raise ValueError(f"unknown scheme {scheme!r}")
    return round(min(max(base + mean(shifts), 0.01), 0.99), 4)

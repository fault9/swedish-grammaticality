"""Compare the error mix of the toy data with real learner errors in DaLAJ-GED.

    python scripts/compare_error_mix.py

Each DaLAJ-GED learner error is typed by aligning the learner sentence with its correction token
by token (word order, split compound, preposition, pronoun, inflection by feature, missing or
superfluous word; anything else is word choice).
"""

import difflib
from collections import Counter

import spacy
from spacy.tokens import Token

from grammaticality.error_generation import ERROR_TARGETS, SPACY_MODEL
from grammaticality.sources import iter_dalaj_pairs

# Coarse type of each generator rule (its toy-data target is counted under that type).
RULE_TYPES = {
    "wrong_verb_form": "verb form", "regularized_verb": "verb form", "infinitive_for_imperative": "verb form",
    "adjective_agreement": "adjective agreement", "participle_agreement": "adjective agreement",
    "periphrastic_comparison": "adjective agreement", "wrong_definiteness": "definiteness",
    "wrong_gender": "gender", "wrong_plural": "number", "v2_violation": "word order",
    "adverb_placement": "word order", "subordinate_inversion": "word order", "wrong_pronoun": "pronoun",
    "wrong_preposition": "preposition", "split_compound": "split compound",
    "missing_subject": "missing word", "missing_word": "missing word", "superfluous_att": "superfluous word",
}
TOY_UNCOVERED = 25  # toy errors with no rule: calques, missing particles, tense sequence, ...
TYPES = ["verb form", "adjective agreement", "definiteness", "gender", "number", "word order", "pronoun",
         "preposition", "split compound", "missing word", "superfluous word", "word choice / other"]


def inflection_type(wrong: Token, right: Token) -> str:
    if right.pos_ in ("VERB", "AUX"):
        return "verb form"
    differs = {f for f in ("Gender", "Definite", "Number")
               if wrong.morph.get(f) != right.morph.get(f)}
    if right.pos_ == "ADJ":
        return "adjective agreement"
    if right.pos_ == "DET":
        return "gender" if "Gender" in differs else "definiteness"
    if "Definite" in differs:
        return "definiteness"
    if "Number" in differs:
        return "number"
    if "Gender" in differs:
        return "gender"
    return "word choice / other"


def classify(wrong_doc, right_doc) -> str:
    wrong = [t.text.lower() for t in wrong_doc]
    right = [t.text.lower() for t in right_doc]
    if wrong != right and sorted(wrong) == sorted(right):
        return "word order"
    ops = [op for op in difflib.SequenceMatcher(a=wrong, b=right, autojunk=False).get_opcodes() if op[0] != "equal"]
    if len(ops) != 1:
        return "word choice / other"
    tag, i1, i2, j1, j2 = ops[0]
    if tag == "replace" and i2 - i1 == 2 and j2 - j1 == 1 and "".join(wrong[i1:i2]) == right[j1]:
        return "split compound"
    if tag == "insert":
        return "missing word"
    if tag == "delete":
        return "superfluous word"
    if i2 - i1 != 1 or j2 - j1 != 1:
        return "word choice / other"
    w, r = wrong_doc[i1], right_doc[j1]
    if r.pos_ == "ADP" and w.pos_ == "ADP":
        return "preposition"
    if r.pos_ == "PRON" and w.pos_ == "PRON":
        return "pronoun"
    if w.lemma_.lower() == r.lemma_.lower() or w.text[:4].lower() == r.text[:4].lower():
        return inflection_type(w, r)
    return "word choice / other"


def shares(counts: Counter) -> dict[str, float]:
    total = sum(counts.values())
    return {t: counts[t] / total for t in TYPES}


def main() -> None:
    nlp = spacy.load(SPACY_MODEL, disable=["ner"])
    toy = Counter()
    for rule, target in ERROR_TARGETS.items():
        toy[RULE_TYPES[rule.__name__]] += target
    toy["word choice / other"] += TOY_UNCOVERED

    pairs = list(iter_dalaj_pairs("train"))
    wrong_docs = nlp.pipe((p.incorrect for p in pairs), batch_size=512)
    right_docs = nlp.pipe((p.correct for p in pairs), batch_size=512)
    dalaj = Counter(classify(w, r) for w, r in zip(wrong_docs, right_docs, strict=True))
    dalaj_grammar = Counter({t: n for t, n in dalaj.items() if t != "word choice / other"})

    toy_s, dalaj_s = shares(toy), shares(dalaj)
    toy_g = shares(Counter({t: n for t, n in toy.items() if t != "word choice / other"}))
    dalaj_g = shares(dalaj_grammar)
    print(f"Toy: {sum(toy.values())} annotated errors; DaLAJ-GED train: {len(pairs)} learner errors\n")
    print("| Error type | Toy | DaLAJ | Toy (grammar only) | DaLAJ (grammar only) |")
    print("|---|---|---|---|---|")
    for t in TYPES:
        grammar = " – | – |" if t == "word choice / other" else f" {toy_g[t]:.1%} | {dalaj_g[t]:.1%} |"
        print(f"| {t} | {toy_s[t]:.1%} | {dalaj_s[t]:.1%} |{grammar}")


if __name__ == "__main__":
    main()

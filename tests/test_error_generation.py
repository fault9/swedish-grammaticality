"""Behaviour of the error generator on hand-picked sentences.

These depend on the pinned spaCy model's analysis (sv_core_news_sm), so they check the
main patterns rather than every possible output.
"""

import copy
import random

import pytest

spacy = pytest.importorskip("spacy")

from grammaticality.error_generation import (  # noqa: E402
    ERROR_RULES,
    ERROR_TARGETS,
    Draft,
    Lexicon,
    adverb_placement,
    infinitive_for_imperative,
    inject_errors,
    missing_subject,
    missing_word,
    participle_agreement,
    periphrastic_comparison,
    regularized_verb,
    split_compound,
    subordinate_inversion,
    superfluous_att,
    v2_violation,
    wrong_definiteness,
    wrong_gender,
    wrong_plural,
    wrong_preposition,
    wrong_verb_form,
)

SENTENCES = [
    "Hur mår du?", "Igår gick jag till affären.", "Han sa att han inte kom eftersom det regnade.",
    "Jag kan simma.", "Det regnar mycket idag.", "Länderna enades om ett gemensamt avtal.",
    "Vi bor i en storstad.", "Jag köpte en ny vinterjacka.", "Han kommer att flytta hit.",
    "Det beror på att fler människor kommer att flytta hit.",
] + ["En vinter är kall.", "Jackan är ny.", "Han har en jacka.", "Bilen är målad.",  # known words
       "Han är en gammal man.", "Jag ska ringa dig."] * 5


@pytest.fixture(scope="module")
def nlp():
    return spacy.load("sv_core_news_sm", disable=["ner"])


@pytest.fixture(scope="module")
def lexicon(nlp):
    lex = Lexicon()
    for doc in nlp.pipe(SENTENCES):
        lex.add(doc)
    return lex


def apply(nlp, lexicon, fn, text, seed=0):
    draft = Draft(nlp(text))
    description = fn(draft, lexicon, random.Random(seed))
    return description, draft.render()


@pytest.mark.parametrize("fn, text, expected", [
    (v2_violation, "Hur mår du?", "Hur du mår?"),
    (v2_violation, "Igår gick jag till affären.", "Igår jag gick till affären."),
    (v2_violation, "Igår har jag ätit pizza.", "Igår jag har ätit pizza."),
    (adverb_placement, "Han sa att han inte kom eftersom det regnade.",
     "Han sa att han kom inte eftersom det regnade."),
    (adverb_placement, "Jag kan inte komma.", "Jag inte kan komma."),
    (adverb_placement, "Han är inte sjuk.", "Han inte är sjuk."),
    (superfluous_att, "Jag kan simma.", "Jag kan att simma."),
    (missing_subject, "Det regnar mycket idag.", "Regnar mycket idag."),
    (wrong_gender, "Länderna enades om ett gemensamt avtal.", "Länderna enades om en gemensamt avtal."),
    (split_compound, "Jag köpte en ny vinterjacka.", "Jag köpte en ny vinter jacka."),
    (participle_agreement, "Huset är målat i rött.", "Huset är målad i rött."),
    (periphrastic_comparison, "Det är kallare idag.", "Det är mer kall idag."),
    (periphrastic_comparison, "Han är äldre än sin bror.", "Han är mer gammal än sin bror."),
    (infinitive_for_imperative, "Ring mig i morgon.", "Ringa mig i morgon."),
    (subordinate_inversion, "Jag vet inte vad han heter.", "Jag vet inte vad heter han."),
    (subordinate_inversion, "Jag undrar om du kan komma.", "Jag undrar om kan du komma."),
    (missing_word, "Jag väntar på bussen.", "Jag väntar bussen."),
    (missing_word, "Igår har jag ätit pizza.", "Igår jag ätit pizza."),
    (missing_word, "Jag känner mannen som bor här.", "Jag känner mannen bor här."),
])
def test_rule_produces_expected_error(nlp, lexicon, fn, text, expected):
    description, output = apply(nlp, lexicon, fn, text)
    assert description is not None
    assert output == expected


@pytest.mark.parametrize("text, expected", [
    ("Hon sprang hem.", "Hon springde hem."),        # tagger calls "sprang" a noun: still found
    ("Han sa att han var trött.", "Han sägde att han var trött."),
    ("Vi gick till skolan.", "Vi gådde till skolan."),
    ("Jag har skrivit ett brev.", "Jag har skrivt ett brev."),
    ("Han tog bussen.", "Han tade bussen."),
])
def test_regularized_verb(nlp, lexicon, text, expected):
    assert apply(nlp, lexicon, regularized_verb, text) == ("over-regularised verb form", expected)


@pytest.mark.parametrize("fn, text", [
    (participle_agreement, "Han har målat huset."),                # supine, not a participle
    (periphrastic_comparison, "Den är intressantare än den andra."),  # "mer intressant" is fine too
    (periphrastic_comparison, "Katter fångar möss."),              # tagged as a comparative
    (infinitive_for_imperative, "Tack för maten."),                # "Tacka för maten!" is an imperative
    (infinitive_for_imperative, "Bor du här?"),                    # a question, not an imperative
    (subordinate_inversion, "Mannen som kom var trött."),          # "som" is the subject
    (adverb_placement, "Jag sa att han också kom."),               # "att han kom också" is fine
    (wrong_plural, "Allt var bra tills Tom tände eld på huset."),  # a name, not a plural noun
    (wrong_definiteness, "Befolkningen bor i områdena kring älven."),  # "i områden kring" is fine
    (v2_violation, "Vad gäller skolan finns det mycket att göra."),  # "Vad skolan gäller" is fine
    (missing_word, "Han sa att han hade ätit."),                   # "att han ätit" is fine
    (missing_word, "Boken som jag läste var bra."),                # "Boken jag läste" is fine
    (missing_word, "Jag tror på dig."),                            # "Jag tror dig" is fine
])
def test_rule_finds_no_error_site(nlp, lexicon, fn, text):
    assert apply(nlp, lexicon, fn, text)[0] is None


def test_governed_preposition_substitute(nlp, lexicon):
    outputs = {apply(nlp, lexicon, wrong_preposition, "Jag väntar på bussen.", seed)[1] for seed in range(10)}
    assert outputs == {"Jag väntar för bussen.", "Jag väntar av bussen."}


def test_every_rule_has_a_target_and_a_weight():
    assert ERROR_TARGETS.keys() == ERROR_RULES.keys()


def test_ambiguous_form_is_left_alone_when_not_a_verb(nlp, lexicon):
    assert apply(nlp, lexicon, regularized_verb, "De åt middag tillsammans.")[0] is None


def test_adjective_first_part_is_not_split(nlp, lexicon):
    lex = copy.deepcopy(lexicon)  # do not change the shared fixture
    lex.adjectives["stor"] += 10
    assert apply(nlp, lex, split_compound, "Vi bor i en storstad.")[0] is None


def test_no_supine_in_subordinate_clause(nlp, lexicon):
    """'att fler människor kommit att flytta' is grammatical (dropped 'har')."""
    for seed in range(20):
        _, output = apply(nlp, lexicon, wrong_verb_form,
                          "Det beror på att fler människor kommer att flytta hit.", seed)
        assert "människor kommit" not in output


def test_inject_errors_is_seeded_and_changes_text(nlp, lexicon):
    doc = nlp("Igår gick jag till affären.")
    a = inject_errors(doc, lexicon, random.Random(1), n_errors=2)
    b = inject_errors(doc, lexicon, random.Random(1), n_errors=2)
    assert a == b and a is not None
    text, errors = a
    assert text != doc.text and 1 <= len(errors) <= 2

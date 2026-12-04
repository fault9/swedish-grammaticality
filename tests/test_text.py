import random

import pytest

from grammaticality.text import clean_paragraph_sentences, dedup_key, is_clean_sentence, sample_passage, split_sentences


def test_split_sentences_respects_swedish_abbreviations():
    text = "Vi köpte bl.a. äpplen och päron. Det kostade ca. 50 kr. Sedan gick vi hem!"
    assert split_sentences(text) == [
        "Vi köpte bl.a. äpplen och päron.",
        "Det kostade ca. 50 kr.",
        "Sedan gick vi hem!",
    ]


def test_split_sentences_handles_questions_and_newlines():
    assert split_sentences("Hur mår du?\nJag mår bra.") == ["Hur mår du?", "Jag mår bra."]


@pytest.mark.parametrize("sentence", [
    "Kommunen har beslutat att bygga en ny förskola i stadsdelen.",
    "Vad kostar biljetten?",
    "Det finns för- och nackdelar med förslaget.",
    "Han blev sjuk p g a en sprucken blindtarm, d v s en vanlig åkomma.",  # undotted abbreviations
])
def test_clean_sentences_are_kept(sentence):
    assert is_clean_sentence(sentence)


@pytest.mark.parametrize("sentence, reason", [
    ("Hej.", "too short"),
    ("kommunen har beslutat att bygga en förskola.", "lowercase start"),
    ("Kommunen har beslutat att bygga en förskola", "no final punctuation"),
    ("Arbetet beräknas vara klart till hös- ten nästa år.", "line-break hyphenation"),
    ("| Ärendetyp | Avgift | 1000 kr |.", "table"),
    ("Namn:                 Ras:  Datum.", "form field"),
    ("Läs mer på www.example.se om detta.", "url"),
    ("ÅRSREDOVISNING FÖR KOMMUNEN OCH BOLAGEN.", "heading in capitals"),
    ("Mellan 2018 och 2019 ökade 1234 till 5678 st.", "mostly numbers"),
    ("Han ställde ut på Stock­ holm Art Fair.", "soft hyphen from PDF"),
    ("Håret ska blekas vid 170A ¡ C i tio minuter.", "mojibake"),
    ("Läs om dina rä t tigh e t e r på sidan.", "letter-spaced PDF text"),
])
def test_debris_is_rejected(sentence, reason):
    assert not is_clean_sentence(sentence), reason


def test_paragraph_with_any_bad_sentence_is_rejected():
    assert clean_paragraph_sentences("Det här är bra. Detta är | en tabell.") is None
    assert clean_paragraph_sentences("Det här är bra. Det här också.") == ["Det här är bra.", "Det här också."]


def test_sample_passage_is_contiguous_and_seeded():
    sentences = ["Ett ett ett.", "Två två två.", "Tre tre tre.", "Fyra fyra fyra."]
    rng_a, rng_b = random.Random(0), random.Random(0)
    a = [sample_passage(sentences, rng_a) for _ in range(20)]
    b = [sample_passage(sentences, rng_b) for _ in range(20)]
    assert a == b
    assert all(p in " ".join(sentences) for p in a)


def test_dedup_key_ignores_case_and_punctuation():
    assert dedup_key("Hur mår du?") == dedup_key("hur  mår du")

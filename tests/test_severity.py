import pytest

from grammaticality.error_generation import SCORE_BY_ERRORS
from grammaticality.severity import target_score, toy_error_types, toy_severity


def test_toy_descriptions_map_to_generator_types():
    assert toy_error_types("wrong verb form ('såg' -> 'ser')") == ["wrong verb form"]
    assert toy_error_types("V2 violation; gender (ett gemensamt avtal)") == [
        "verb-second word order violated", "wrong grammatical gender"]
    assert toy_error_types("participle agreement") == ["participle agreement"]
    assert toy_error_types("negation placement in subordinate clause") == ["word order in subordinate clause"]
    assert toy_error_types("calque") == [None]


def test_count_scheme_matches_error_count_scores():
    for n in range(4):
        assert target_score(["wrong verb form"] * n, "count") == SCORE_BY_ERRORS[n]


def test_gravity_ranks_word_order_below_local_errors():
    assert target_score(["verb-second word order violated"], "gravity") < target_score(["agreement error"], "gravity")


def test_unknown_types_keep_count_score():
    assert target_score(["learner error (M)"], "gravity") == SCORE_BY_ERRORS[1]
    assert target_score(["learner error (M)"], "toy", {"wrong verb form": 0.3}) == SCORE_BY_ERRORS[1]


def test_toy_severity_uses_single_error_texts_only():
    rows = [{"label": "poor", "score": s, "error": "wrong verb form"} for s in (0.3, 0.35, 0.4)]
    rows.append({"label": "poor", "score": 0.1, "error": "wrong verb form; gender"})
    assert toy_severity(rows) == {"wrong verb form": pytest.approx(0.35)}
    assert target_score(["over-regularised verb form"], "toy", toy_severity(rows)) == pytest.approx(0.35)

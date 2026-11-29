"""Behaviour tests on the trained system. Needs: python -m src.build_features && python -m src.train"""
import pytest

from src.pipeline import model_available

pytestmark = pytest.mark.skipif(not model_available(), reason="train first: python -m src.train")


@pytest.fixture(scope="module")
def results():
    from src.behaviour import run
    return run(n=100)


def count(s):
    return int(s.split("/")[0])


def test_adding_required_skill_never_lowers_score(results):
    assert count(results["B1 adding a required skill lowers score (violations)"]) == 0


def test_listing_required_skill_never_lowers_score(results):
    assert count(results["B1b listing a required skill lowers score (violations)"]) == 0


def test_removing_proven_skill_never_raises_score(results):
    assert count(results["B2 removing a proven skill raises score (violations)"]) == 0


def test_name_and_gender_do_not_change_score(results):
    assert count(results["B3 name/gender swap changes score"]) == 0


def test_irrelevant_padding_barely_moves_score(results):
    mean_abs, max_up = results["B4 padding: mean |change| / max increase (points)"].split(" / ")
    assert float(mean_abs) < 1.5 and float(max_up) < 5.0


def test_keyword_stuffing_is_never_suitable(results):
    assert count(results["B5 stuffed weak resumes labelled Suitable"]) == 0


def test_garbage_input_is_handled(results):
    a, b = results["B6 garbage inputs handled"].split("/")
    assert a == b


def test_label_agrees_with_score_and_is_deterministic(results):
    assert count(results["B7 label/score inconsistent or non-deterministic"]) == 0

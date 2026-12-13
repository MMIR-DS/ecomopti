"""Tests for deterministic development-only tuning candidate generation."""
from ecomopti.phase3.research.tuning_v1 import _candidate_set


def test_candidate_set_is_deterministic_and_includes_baseline():
    first = _candidate_set("dr", budget=4, seed=1234)
    second = _candidate_set("dr", budget=4, seed=1234)
    assert first == second
    assert first[0] == {}
    assert len(first) == 4
    assert all("hist_gradient_boosting" in candidate for candidate in first[1:])
    assert all("propensity_logistic" in candidate for candidate in first[1:])
    assert all("propensity_clip" in candidate for candidate in first[1:])


def test_s_and_t_candidates_do_not_include_propensity_parameters():
    for learner in ("s", "t"):
        candidates = _candidate_set(learner, budget=3, seed=4321)
        assert all("propensity_logistic" not in candidate for candidate in candidates)
        assert all("propensity_clip" not in candidate for candidate in candidates)


def test_candidate_budget_must_include_baseline_and_search_candidate():
    import pytest

    with pytest.raises(ValueError, match="at least 2"):
        _candidate_set("s", budget=1, seed=7)

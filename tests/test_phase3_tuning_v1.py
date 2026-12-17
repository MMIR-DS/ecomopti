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


def test_development_search_runs_without_generating_validation_or_locked_test():
    import numpy as np
    import pandas as pd

    from ecomopti.phase3.research.tuning_v1 import run_development_hyperparameter_search

    rng = np.random.default_rng(81)
    n = 240
    development = pd.DataFrame({
        "customerID": [f"dev-{i}" for i in range(n)],
        "x_risk": rng.normal(size=n),
        "x_value": rng.normal(size=n),
        "x_tenure": rng.gamma(shape=2.0, scale=12.0, size=n),
    })
    report = run_development_hyperparameter_search(
        development,
        id_column="customerID",
        capacity_fractions=(0.10,),
        data_seeds=(101,),
        learner_kinds=("s",),
        candidate_budget=2,
        search_seed=17,
        n_splits=3,
    )
    assert report["status"] == "development_only_tuning_search"
    assert report["validation_generated"] is False
    assert report["validation_evaluated"] is False
    assert report["locked_test_generated"] is False
    assert report["locked_test_evaluated"] is False
    assert report["oracle_training_leakage"] is False
    assert report["prediction_frozen_before_oracle_read"] is True
    assert len(report["trials"]) == 2
    assert all(trial["failure"] is None for trial in report["trials"])
    assert all(trial["successful_fold_count"] == 6 for trial in report["trials"])
    assert report["selected_configurations_by_primary_pehe"]["s"] is not None

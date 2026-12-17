"""Tests for the conditional Monte Carlo precision pilot."""
import numpy as np
import pandas as pd

from ecomopti.phase3.research.monte_carlo_precision_v1 import (
    _required_replicates_for_relative_half_width,
    _summarize,
    run_monte_carlo_precision_pilot,
)


def _features(start, n=300):
    rng = np.random.default_rng(start)
    return pd.DataFrame({
        "customerID": [f"customer-{start}-{index}" for index in range(n)],
        "x_risk": rng.normal(size=n),
        "x_value": rng.normal(size=n),
        "x_tenure": rng.gamma(shape=2.0, scale=12.0, size=n),
    })


def test_required_replicates_increase_with_tighter_precision_target():
    loose = _required_replicates_for_relative_half_width(0.25)
    medium = _required_replicates_for_relative_half_width(0.20)
    tight = _required_replicates_for_relative_half_width(0.10)
    assert 2 < loose < medium < tight


def test_metric_summary_reports_monte_carlo_interval_and_projection():
    summary = _summarize([1.0, 2.0, 3.0, 4.0])
    assert summary["n"] == 4
    assert summary["mean"] == 2.5
    assert summary["sample_sd"] > 0.0
    assert summary["ci_lower"] < summary["mean"] < summary["ci_upper"]
    assert summary["ci_half_width_over_sd"] > 0.0
    assert set(summary["planning_replicates_for_relative_half_width"]) == {
        "0.25", "0.2", "0.1"
    }


def test_precision_pilot_crosses_data_and_model_seeds_without_locked_test(tmp_path):
    report = run_monte_carlo_precision_pilot(
        _features(11),
        _features(22),
        id_column="customerID",
        capacity_fractions=(0.10,),
        data_seeds=(101, 211),
        model_seeds=(41,),
        n_splits=3,
        output_path=tmp_path / "precision.json",
    )
    assert report["status"] == "exploratory_monte_carlo_precision_pilot"
    assert report["replicate_count"] == 2
    assert report["parameter_seed_axis"] == "not_included_fixed_dgp_parameters"
    assert report["learner_configurations"]["s"]["random_state"] is None
    assert report["learner_random_states_by_model_seed"]["41"]["s"] == 41
    assert report["locked_test_generated"] is False
    assert report["locked_test_evaluated"] is False
    assert set(report["validation_scenario_ids"]) == {
        "val_poor_overlap_sparse",
        "val_nonlinear_piecewise_harm",
    }
    assert set(report["summary"]) == set(report["validation_scenario_ids"])
    for scenario_results in report["summary"].values():
        assert set(scenario_results) == {"s", "t", "x", "r", "dr"}
        for learner_metrics in scenario_results.values():
            assert "effect.cate_rmse_pehe" in learner_metrics
            assert learner_metrics["effect.cate_rmse_pehe"]["n"] == 2
    assert (tmp_path / "precision.json").exists()

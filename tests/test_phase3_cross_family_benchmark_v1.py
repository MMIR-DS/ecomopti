"""Tests for the development/validation-only cross-family benchmark runner."""
import numpy as np
import pandas as pd
import pytest

from ecomopti.phase3.research.cross_family_benchmark_v1 import (
    run_registry_validation_benchmark,
)


def _features(start, n=700):
    rng = np.random.default_rng(start)
    return pd.DataFrame({
        "customerID": [f"customer-{start}-{i}" for i in range(n)],
        "x_risk": rng.normal(size=n),
        "x_value": rng.normal(size=n),
        "x_tenure": rng.gamma(shape=2.0, scale=12.0, size=n),
    })


def test_runner_trains_on_development_and_evaluates_validation_only(tmp_path):
    development = _features(11)
    validation = _features(22)
    report = run_registry_validation_benchmark(
        development,
        validation,
        id_column="customerID",
        capacity_fractions=(0.10, 0.20),
        data_seed=303,
        model_seed=404,
        n_splits=3,
        output_path=tmp_path / "cross_family_report.json",
    )

    assert report["status"] == "exploratory_validation_only"
    assert report["decision_grade"] is False
    assert report["confirmatory"] is False
    assert report["locked_test_generated"] is False
    assert report["locked_test_evaluated"] is False
    assert report["oracle_training_leakage"] is False
    assert report["prediction_frozen_before_oracle_read"] is True
    assert len(report["development_scenario_ids"]) == 6
    assert len(report["validation_scenario_ids"]) == 2
    assert set(report["learner_kinds"]) == {"s", "t", "x", "r", "dr"}
    assert set(report["learner_configurations"]) == set(report["learner_kinds"])
    assert report["learner_configurations"]["dr"]["n_splits"] == 3
    assert report["learner_configurations"]["dr"]["propensity_clip"] == [0.05, 0.95]
    assert report["learner_configurations"]["s"]["base_estimator"]["class"] == "HistGradientBoostingClassifier"
    assert report["training"]["n_rows"] == 6 * len(development)
    assert report["training"]["n_rows"] > len(development)
    assert set(report["validation"]["scenario_results"]) == set(
        report["validation_scenario_ids"]
    )
    for scenario_id in report["validation_scenario_ids"]:
        for learner in report["learner_kinds"]:
            result = report["validation"]["scenario_results"][scenario_id][learner]
            assert result["effect_metrics"]["cate_rmse_pehe"] >= 0.0
            assert set(result["policy_metrics"]) == {"0.1", "0.2"}
    saved = (tmp_path / "cross_family_report.json").read_text(encoding="utf-8")
    assert '"locked_test_generated": false' in saved


def test_runner_rejects_outcome_leakage_and_overlapping_ids():
    development = _features(31, 100)
    validation = _features(32, 100)
    leaked = development.copy()
    leaked["E"] = np.random.default_rng(1).binomial(1, 0.3, size=len(leaked))
    with pytest.raises(ValueError, match="forbidden"):
        run_registry_validation_benchmark(
            leaked,
            validation,
            id_column="customerID",
            capacity_fractions=(0.10,),
            data_seed=1,
            model_seed=2,
        )

    overlapping = validation.copy()
    overlapping.loc[0, "customerID"] = development.loc[0, "customerID"]
    with pytest.raises(ValueError, match="disjoint"):
        run_registry_validation_benchmark(
            development,
            overlapping,
            id_column="customerID",
            capacity_fractions=(0.10,),
            data_seed=1,
            model_seed=2,
        )


def test_runner_rejects_invalid_controls():
    development = _features(41, 100)
    validation = _features(42, 100)
    with pytest.raises(ValueError, match="capacity fractions"):
        run_registry_validation_benchmark(
            development,
            validation,
            id_column="customerID",
            capacity_fractions=(0.0,),
            data_seed=1,
            model_seed=2,
        )
    with pytest.raises(ValueError, match="unsupported learners"):
        run_registry_validation_benchmark(
            development,
            validation,
            id_column="customerID",
            capacity_fractions=(0.10,),
            data_seed=1,
            model_seed=2,
            learner_kinds=("magic",),
        )
    with pytest.raises(ValueError, match="unsupported simulator config"):
        run_registry_validation_benchmark(
            development,
            validation,
            id_column="customerID",
            capacity_fractions=(0.10,),
            data_seed=1,
            model_seed=2,
            config_overrides={"use_oracle": True},
        )

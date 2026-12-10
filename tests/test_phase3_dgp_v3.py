"""Tests for the Stage C v3 DGP and validation protocol."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecomopti.phase3.dgp_v3 import generate_v3_splits
from ecomopti.phase3.benchmark_v3 import (
    _bootstrap_policy, _policy_value, _risk_priority, _select, run_benchmark,
)


def _splits(seed=3):
    rng = np.random.default_rng(seed)
    result = {}
    for name, n in (("train", 1200), ("val", 400), ("test", 400)):
        tenure = rng.integers(1, 73, n)
        charges = rng.uniform(20, 120, n)
        monthly = (rng.random(n) < 0.55).astype(float)
        logits = -1.4 - 0.012 * tenure + 0.012 * charges + 0.35 * monthly
        event = rng.binomial(1, 1 / (1 + np.exp(-logits)))
        result[name] = pd.DataFrame({
            "customerID": [f"{name}-{i}" for i in range(n)],
            "E": event, "T": tenure, "tenure": tenure.astype(float),
            "MonthlyCharges": charges, "Contract_Month-to-month": monthly,
            "SeniorCitizen": rng.integers(0, 2, n).astype(float),
        })
    return result


def _gen(tmp_path, random_seed=11, dgp_seed=22, scenario="reference_infeasible"):
    return generate_v3_splits(
        _splits(), tmp_path, random_seed=random_seed, dgp_seed=dgp_seed,
        economic_scenario=scenario,
    )


def test_random_seed_changes_assignment_and_outcomes_not_dgp_truth(tmp_path):
    first = _gen(tmp_path / "a", random_seed=11, dgp_seed=22)["splits"]["val"]
    second = _gen(tmp_path / "b", random_seed=12, dgp_seed=22)["splits"]["val"]
    for col in ("true_p0", "true_p1", "true_delta_p", "true_propensity"):
        np.testing.assert_array_equal(first[col], second[col])
    assert not np.array_equal(first["A"], second["A"])
    assert not np.array_equal(first["Y"], second["Y"])


def test_dgp_seed_changes_underlying_response_function(tmp_path):
    first = _gen(tmp_path / "a", dgp_seed=22)["splits"]["val"]
    second = _gen(tmp_path / "b", dgp_seed=23)["splits"]["val"]
    assert not np.allclose(first["true_delta_p"], second["true_delta_p"])


def test_potential_outcome_sign_and_net_value_identity(tmp_path):
    result = _gen(tmp_path)
    for frame in result["splits"].values():
        np.testing.assert_allclose(frame["true_delta_p"], frame["true_p0"] - frame["true_p1"])
        np.testing.assert_allclose(frame["true_effect_y1_minus_y0"], frame["true_p1"] - frame["true_p0"])
        np.testing.assert_allclose(
            frame["true_incremental_net_value"],
            frame["true_delta_p"] * frame["synthetic_value_at_risk"] - frame["synthetic_treatment_cost"],
        )


def test_reference_scenario_is_explicitly_economically_infeasible(tmp_path):
    result = _gen(tmp_path)["splits"]
    for split in ("val", "test"):
        frame = result[split]
        assert frame["true_incremental_net_value"].max() < 0
        oracle = _select(frame["true_incremental_net_value"].to_numpy(), 0.20)
        assert oracle.sum() == 0
        assert _policy_value(frame, oracle) == 0.0


def test_risk_priority_is_not_mislabelled_as_treatment_benefit(tmp_path):
    frame = _gen(tmp_path)["splits"]["val"]
    score = _risk_priority(frame)
    np.testing.assert_allclose(score, frame["true_p0"] * frame["synthetic_value_at_risk"])
    assert (score > 0).all()


def test_select_supports_full_capacity_risk_priority_and_positive_only_model():
    values = np.array([1.0, 4.0, 2.0, 3.0])
    assert _select(values, 0.5, require_positive=False).sum() == 2
    assert _select(np.array([-1.0, -2.0]), 0.5, require_positive=True).sum() == 0


def test_bootstrap_reports_absolute_value_and_relative_comparison(tmp_path):
    generated = _gen(tmp_path)["splits"]
    features = ["tenure", "MonthlyCharges", "Contract_Month-to-month", "SeniorCitizen"]
    result = _bootstrap_policy(
        generated["train"], generated["val"], features, "interaction_logistic",
        0.20, 3, 55,
    )
    assert result["absolute_net_value"]["n"] == 3
    assert result["net_value_delta_vs_risk_priority"]["n"] == 3


def test_small_benchmark_selects_model_on_validation_and_keeps_test_separate(tmp_path):
    result = run_benchmark(
        _splits(), tmp_path / "benchmark", seeds=2,
        bootstrap_replicates=0, random_draws=10,
    )
    assert result["selected_model_from_validation_only"] in {"hgb_s", "interaction_logistic"}
    assert result["decision"]["test_model_selected_using_validation_only"] is True
    assert result["decision"]["seed_level_gate"] in {"GO", "NO-GO"}
    assert result["decision"]["bootstrap_gate"] == "NOT RUN"
    assert result["validation"]["random_policy_value"]["n"] == 2
    assert result["test"]["net_value_delta_vs_random"]["n"] == 2
    assert (tmp_path / "benchmark" / "locked_test_metrics.csv").exists()


def test_bootstrap_gate_is_not_mislabeled_when_replicates_run(tmp_path):
    result = run_benchmark(
        _splits(), tmp_path / "bootstrap", seeds=2,
        bootstrap_replicates=2, random_draws=3,
    )
    assert result["bootstrap"]["val"]["absolute_net_value"]["n"] == 2
    assert result["bootstrap"]["test"]["absolute_net_value"]["n"] == 2
    assert result["decision"]["bootstrap_gate"] in {"GO", "NO-GO"}


@pytest.mark.parametrize("scenario", ["reference_infeasible", "low_cost_sensitivity", "higher_margin_sensitivity"])
def test_economic_scenarios_are_declared_and_separate(tmp_path, scenario):
    result = _gen(tmp_path / scenario, scenario=scenario)
    assert result["manifest"]["economics"]["scenario"] == scenario
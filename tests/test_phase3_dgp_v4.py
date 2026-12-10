"""Stage C v4 confirmation protocol tests."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecomopti.phase3.dgp_v4 import (
    build_fixed_baseline_and_propensity,
    freeze_response_parameters,
    resample_and_generate,
)
from ecomopti.phase3.benchmark_v4 import (
    SCENARIOS,
    _dr_net_contributions,
    _select_positive,
    _select_top,
    run_confirmation,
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
            "E": event,
            "T": tenure,
            "tenure": tenure.astype(float),
            "MonthlyCharges": charges,
            "Contract_Month-to-month": monthly,
            "SeniorCitizen": rng.integers(0, 2, n).astype(float),
        })
    return result


def test_outer_response_parameters_are_reproducible_and_distinct(tmp_path):
    base = build_fixed_baseline_and_propensity(_splits(), tmp_path / "base")
    p1 = freeze_response_parameters(base, 82000)
    p1_repeat = freeze_response_parameters(base, 82000)
    p2 = freeze_response_parameters(base, 82001)
    assert p1 == p1_repeat
    assert p1 != p2
    assert p1.threshold == p1_repeat.threshold


def test_inner_resampling_keeps_outer_truth_and_fixed_baseline(tmp_path):
    base = build_fixed_baseline_and_propensity(_splits(), tmp_path / "base")
    params = freeze_response_parameters(base, 82000)
    first = resample_and_generate(base, params, random_seed=1100000, resample_seed=1200000)
    second = resample_and_generate(base, params, random_seed=1100001, resample_seed=1200000)
    for split in ("train", "val", "test"):
        a, b = first[split], second[split]
        assert a["customerID"].is_unique
        assert len(a) == len(base[split])
        np.testing.assert_array_equal(a["true_p0"], b["true_p0"])
        np.testing.assert_array_equal(a["true_propensity"], b["true_propensity"])
        np.testing.assert_array_equal(a["true_delta_p"], b["true_delta_p"])
        assert not np.array_equal(a["A"], b["A"])
        assert not np.array_equal(a["Y"], b["Y"])


def test_dr_policy_contribution_uses_known_propensity_and_correct_sign():
    frame = pd.DataFrame({
        "A": [0, 1],
        "Y": [1, 0],
        "true_propensity": [0.5, 0.5],
    })
    mu0 = np.array([0.2, 0.2])
    mu1 = np.array([0.1, 0.1])
    result = _dr_net_contributions(frame, mu0, mu1, np.array([10.0, 10.0]), 1.0)
    np.testing.assert_allclose(result, np.array([16.0, 2.0]))


def test_policy_selectors_enforce_capacity_and_no_action():
    selected = _select_positive(np.array([-1.0, 3.0, 2.0, 0.5, -0.1]), 0.4)
    assert selected.sum() == 2
    assert selected.tolist() == [False, True, True, False, False]
    assert _select_positive(np.array([-1.0, -2.0]), 0.5).sum() == 0
    assert _select_top(np.array([1.0, 5.0, 2.0, 3.0]), 0.5).sum() == 2


def test_all_economic_scenarios_are_frozen_and_separate():
    assert SCENARIOS == {
        "reference_infeasible": {"margin": 0.30, "cost": 10.00},
        "low_cost_sensitivity": {"margin": 0.30, "cost": 0.50},
        "higher_margin_sensitivity": {"margin": 0.50, "cost": 0.50},
    }


def test_small_confirmation_runs_complete_pipeline_and_writes_evidence(tmp_path):
    result = run_confirmation(
        _splits(), tmp_path / "confirmation",
        outer_draws=2, inner_repetitions=2,
        hierarchical_bootstrap_replicates=20,
    )
    assert result["manifest"]["complete_pipeline_repetitions"] == 4
    assert result["manifest"]["scenario_evaluations"] == 12
    assert result["manifest"]["capacity_fraction"] == 0.20
    assert result["decision"]["dr_is_formal_gate"] is False
    assert result["decision"]["simulator_truth_used_for_model_selection"] is False
    assert result["decision"]["stage_d_authorized"] is False
    assert set(result["scenarios"]) == set(SCENARIOS)
    metrics = pd.read_csv(tmp_path / "confirmation" / "repetition_metrics.csv")
    assert len(metrics) == 12
    assert metrics.groupby("scenario").size().eq(4).all()
    assert metrics["chosen_model"].isin({"hgb_s", "interaction_logistic", "no_action"}).all()
    assert (tmp_path / "confirmation" / "summary.json").exists()
    assert (tmp_path / "confirmation" / "manifest_v4.json").exists()
    assert (tmp_path / "confirmation" / "outer_draw_summary.csv").exists()
    assert (tmp_path / "confirmation" / "model_selection_stability.csv").exists()
    assert (tmp_path / "confirmation" / "calibration_diagnostics.csv").exists()
    for scenario in SCENARIOS:
        assert "hierarchical_bootstrap_ci95_lower" in result["scenarios"][scenario]["primary_metrics"]["uplift_true_value"]
        assert "absolute_value_empirical_coverage" in result["scenarios"][scenario]["dr_diagnostics"]

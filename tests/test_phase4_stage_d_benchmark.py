"""Small synthetic smoke test for Stage D multi-seed policy evaluation."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecomopti.phase4.stage_d_benchmark import run_stage_d_multiseed


def _split(prefix, n, seed):
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 72, size=n)
    charges = rng.uniform(25.0, 115.0, size=n)
    monthly_contract = rng.binomial(1, 0.55, size=n)
    senior = rng.binomial(1, 0.20, size=n)
    logit = -2.0 + 0.018 * (charges - 65.0) - 0.018 * (tenure - 24.0) + 0.45 * monthly_contract
    probability = 1.0 / (1.0 + np.exp(-logit))
    event = rng.binomial(1, probability)
    return pd.DataFrame({
        "customerID": [prefix + "-" + str(i) for i in range(n)],
        "E": event.astype(int),
        "T": tenure.astype(int),
        "MonthlyCharges": charges,
        "tenure": tenure.astype(float),
        "Contract_Month-to-month": monthly_contract.astype(float),
        "SeniorCitizen": senior.astype(float),
    })


def test_stage_d_multiseed_pipeline_writes_locked_test_and_lineage_evidence(tmp_path):
    splits = {
        "train": _split("TR", 240, 11),
        "val": _split("VA", 100, 23),
        "test": _split("TE", 100, 37),
    }
    result = run_stage_d_multiseed(
        splits,
        tmp_path / "stage-d-smoke",
        outer_draws=2,
        inner_repetitions=2,
        capacity_fraction=0.20,
        budget_fraction=0.20,
        bootstrap_replicates=50,
    )
    output = tmp_path / "stage-d-smoke"
    metrics = pd.read_csv(output / "policy_repetition_metrics.csv")
    lineage = pd.read_csv(output / "prediction_lineage.csv")

    assert len(metrics) == 2 * 2 * 3
    assert metrics[["outer_draw", "inner_rep", "scenario"]].drop_duplicates().shape[0] == 12
    assert metrics["oracle_optimality_proven"].all()
    assert metrics["uplift_optimality_proven"].all()
    assert (metrics["uplift_total_cost"] <= metrics["budget"] + 1e-8).all()
    assert (metrics["risk_total_cost"] <= metrics["budget"] + 1e-8).all()
    assert (metrics["uplift_selected_count"] <= metrics["capacity_limit"]).all()
    assert (metrics["risk_selected_count"] <= metrics["capacity_limit"]).all()
    assert set(lineage["split_role"]) == {"validation", "test"}
    assert set(lineage["model_kind"]).issuperset({"hgb_s", "interaction_logistic", "control_logistic_risk"})
    assert result["decision"]["status"] == "EXPLORATORY_MULTI_SEED_EVALUATION_NO_FORMAL_GO_GATE"
    assert result["decision"]["locked_test_used_for_model_or_policy_selection"] is False
    assert (output / "representative_prediction_artifacts" / "validation_hgb_s.csv").exists()
    assert (output / "representative_prediction_artifacts" / "test_truth_evaluation_only.csv").exists()

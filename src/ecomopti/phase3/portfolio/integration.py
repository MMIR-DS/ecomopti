"""End-to-end Version A integration: Phase 3 estimated tau -> Phase 4 economics."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import uuid

import joblib
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from ecomopti.phase3.research.estimators import MetaLearner
from ecomopti.phase3.research.scenarios import generate_scenario_splits
from ecomopti.phase4.economics import merge_economic_inputs, compute_synthetic_economics
from ecomopti.phase4.engine import ilp_optimize
from .runner import _features
from .phase4_adapter import (
    build_estimated_prediction_artifact,
    write_estimated_prediction_artifact,
)


def run_phase3_to_phase4(
    base_splits: Mapping[str, pd.DataFrame],
    feature_names: Sequence[str],
    *,
    simulator_manifest: Mapping[str, object],
    output_dir: str | Path,
    source_commit: str,
    scenario: str = "smooth_heterogeneous",
    learner_name: str = "t",
    model_seed: int = 42,
    random_seed: int = 20261212,
    effect_amplitude: float = 0.035,
    budget: float,
    margin_rate: float,
    max_customers: int | None = None,
    random_repetitions: int = 200,
    run_id: str | None = None,
) -> dict:
    """Train one Phase 3 learner and pass its estimated effects into Phase 4.

    Version A uses simulator-known p0 and estimated tau_hat. Simulator true p1
    and true CATE are retained only for post-hoc evaluation and are never
    written into the Phase 4 prediction artifact or used by its optimizer.
    """
    if learner_name not in {"s", "t"}:
        raise ValueError("Version A portfolio integration currently supports S- and T-Learners")
    if set(base_splits) != {"train", "val", "test"}:
        raise ValueError("base_splits must contain train, val, and test")
    names = tuple(feature_names)
    if not names or len(set(names)) != len(names):
        raise ValueError("feature_names must be non-empty and unique")
    run_id = run_id or uuid.uuid4().hex
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must be a non-empty string")
    root = Path(output_dir) / run_id
    root.mkdir(parents=True, exist_ok=False)

    generated = generate_scenario_splits(
        base_splits,
        root / "scenario_data" / scenario,
        scenario=scenario,
        random_seed=random_seed,
        effect_amplitude=effect_amplitude,
    )
    train = generated["splits"]["train"]
    validation = generated["splits"]["val"]
    x_train = _features(train, names, "synthetic_train")
    x_validation = _features(validation, names, "synthetic_validation")

    learner = MetaLearner(learner_name, random_state=model_seed).fit(
        x_train,
        train["A"].to_numpy(dtype=int),
        train["Y"].to_numpy(dtype=int),
    )
    model_path = root / "model" / "phase3_meta_learner.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(learner, model_path)
    # Version A has simulator-known baseline risk. Estimate P(Y=1|X,A=1)
    # directly with a probabilistic S/T outcome model, then contrast it with
    # the known p0. This preserves valid probabilities without row-wise clipping.
    estimated_p1 = learner.predict_outcome(x_validation, treatment=1)
    estimated_tau = estimated_p1 - validation["true_p0"].to_numpy(dtype=float)

    artifact = build_estimated_prediction_artifact(
        validation,
        estimated_tau,
        split="val",
        source_commit=source_commit,
        model_name="{}-Learner".format(learner_name.upper()),
        simulator_manifest=dict(simulator_manifest),
    )
    artifact_path = write_estimated_prediction_artifact(
        artifact, root / "artifacts" / scenario / "{}_estimated_p0_p1.csv".format(learner_name)
    )

    true_tau = validation["true_effect_y1_minus_y0"].to_numpy(dtype=float)
    effect_rmse = float(np.sqrt(np.mean((estimated_tau - true_tau) ** 2)))
    rank_correlation = None
    if np.ptp(estimated_tau) > 1e-12 and np.ptp(true_tau) > 1e-12:
        rank_correlation = float(
            pd.Series(estimated_tau).corr(pd.Series(true_tau), method="spearman")
        )

    from ecomopti.phase4.estimated import run_estimated_phase4

    phase4_report = run_estimated_phase4(
        prediction_artifact=str(artifact_path),
        split="val",
        budget=budget,
        margin_rate=margin_rate,
        max_customers=max_customers,
        random_repetitions=random_repetitions,
        random_seed=random_seed,
        report_dir=root / "phase4_reports",
        selection_dir=root / "phase4_selections",
        base_customers=validation[["customerID", "MonthlyCharges"]].copy(),
    )

    # Truth is introduced only after the estimated-input optimizer has finished.
    # This separate evaluation block measures allocation regret; it cannot affect
    # the Phase 3 predictions or the Phase 4 estimated-input optimization.
    truth_predictions = pd.DataFrame({
        "customerID": validation["customerID"].astype(str),
        "base_churn_probability": validation["true_p0"].to_numpy(dtype=float),
        "treated_churn_probability": validation["true_p1"].to_numpy(dtype=float),
        "treatment_cost": validation["synthetic_treatment_cost"].to_numpy(dtype=float),
    })
    truth_customers = validation[["customerID", "MonthlyCharges"]].copy()
    truth_population = merge_economic_inputs(truth_customers, truth_predictions)
    truth_population = compute_synthetic_economics(truth_population, margin_rate=margin_rate)
    truth_oracle_selected, truth_oracle_metrics = ilp_optimize(
        truth_population, budget, max_customers
    )
    truth_oracle_value = float(truth_oracle_metrics["expected_net_value"])
    truth_by_id = truth_population.assign(
        customerID=truth_population["customerID"].astype(str)
    ).set_index("customerID")
    policy_evaluations = {}
    for policy_name, selection_path in phase4_report["artifacts"].items():
        if policy_name == "report":
            continue
        selected = pd.read_csv(selection_path)
        selected_ids = selected["customerID"].astype(str).tolist()
        selected_truth = truth_by_id.loc[selected_ids] if selected_ids else truth_by_id.iloc[0:0]
        true_value = float(selected_truth["expected_net_value"].sum())
        selected_count = len(selected_truth)
        policy_evaluations[policy_name] = {
            "selected_count": int(selected_count),
            "spend": float(selected_truth["treatment_cost"].sum()),
            "true_expected_net_value": true_value,
            "harmful_action_share": (
                float((selected_truth["absolute_churn_reduction"] < 0.0).mean())
                if selected_count else 0.0
            ),
            "regret_vs_synthetic_truth_oracle": float(truth_oracle_value - true_value),
            "false_action_fraction": (
                float(selected_count / len(validation)) if scenario == "exact_null" else None
            ),
        }
    policy_evaluations["no_action"] = {
        "selected_count": 0,
        "spend": 0.0,
        "true_expected_net_value": 0.0,
        "harmful_action_share": 0.0,
        "regret_vs_synthetic_truth_oracle": truth_oracle_value,
        "false_action_fraction": 0.0 if scenario == "exact_null" else None,
    }
    truth_oracle_summary = {
        "method": "evaluation_only_synthetic_truth_oracle",
        "selected_count": int(len(truth_oracle_selected)),
        "total_cost": float(truth_oracle_metrics["total_cost"]),
        "true_expected_net_value": truth_oracle_value,
        "optimality_proven": bool(truth_oracle_metrics["optimality_proven"]),
        "decision_grade": False,
        "used_by_phase4_optimizer": False,
    }
    result = {
        "status": "PHASE3_TO_PHASE4_ESTIMATED_SIMULATION_COMPLETE",
        "run_id": run_id,
        "run_directory": str(root.resolve()),
        "decision_grade": False,
        "scenario": scenario,
        "learner": learner_name.upper(),
        "estimand": "tau(x)=E[Y(1)-Y(0)|X=x]; negative means churn reduction",
        "validation_effect_rmse": effect_rmse,
        "validation_effect_rank_correlation": rank_correlation,
        "artifact_path": str(artifact_path),
        "artifact_type": "estimated_tau_with_known_synthetic_p0",
        "evidence_status": "estimated_effect_known_synthetic_baseline",
        "simulator_contract": {
            "simulator_version": simulator_manifest.get("simulator_version"),
            "outcome": simulator_manifest.get("outcome"),
            "baseline_risk": simulator_manifest.get("baseline_risk"),
        },
        "truth_usage": {
            "true_p0": "used only as known synthetic baseline input",
            "true_p1": "not included in Phase 4 artifact or optimizer",
            "true_tau": "post-hoc evaluation only",
        },
        "phase4": phase4_report,
        "evaluation_only_synthetic_truth_oracle": truth_oracle_summary,
        "policy_evaluation_against_synthetic_truth": policy_evaluations,
        "limitations": [
            "The baseline probability is known simulator truth; treatment effect is estimated.",
            "This is a mixed-evidence engineering experiment, not a fully estimated real-world workflow.",
            "Treatment assignment, outcomes, effects, costs, and economic value are synthetic.",
            "The Phase 4 ILP is exact only conditional on estimated inputs; it is not a true oracle.",
            "Decision-grade targeting and real campaign use are not supported.",
        ],
    }
    report_path = root / "phase3_phase4_integration_report.json"
    manifest_path = root / "run_manifest.json"
    result["artifacts"] = {
        "integration_report": str(report_path),
        "run_directory": str(root.resolve()),
        "model": str(model_path),
        "prediction_artifact": str(artifact_path),
        "phase4_report": phase4_report["artifacts"]["report"],
        "run_manifest": str(manifest_path),
    }
    report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    def frame_digest(frame):
        payload = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def file_digest(file_path):
        return hashlib.sha256(Path(file_path).read_bytes()).hexdigest()

    phase1_manifest_path = Path("artifacts/phase1/manifest.json")
    phase1_manifest = (
        json.loads(phase1_manifest_path.read_text(encoding="utf-8"))
        if phase1_manifest_path.is_file() else {}
    )
    artifact_files = {
        str(file_path.relative_to(root)): file_digest(file_path)
        for file_path in sorted(root.rglob("*"))
        if file_path.is_file() and file_path != manifest_path
    }
    run_manifest = {
        "schema_version": "ecomopti.run_bundle.v1",
        "run_id": run_id,
        "source_commit": source_commit,
        "simulator_contract": {
            "simulator_version": simulator_manifest.get("simulator_version"),
            "outcome": simulator_manifest.get("outcome"),
            "baseline_risk": simulator_manifest.get("baseline_risk"),
        },
        "scenario": scenario,
        "learner": learner_name.upper(),
        "model_seed": int(model_seed),
        "random_seed": int(random_seed),
        "effect_amplitude": float(effect_amplitude),
        "budget_assumption": float(budget),
        "margin_rate_assumption": float(margin_rate),
        "feature_schema": {
            "columns": list(names),
            "sha256": hashlib.sha256(
                json.dumps(list(names), separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
        },
        "source_data": {
            "phase1_manifest_path": str(phase1_manifest_path),
            "phase1_manifest_sha256": (
                file_digest(phase1_manifest_path)
                if phase1_manifest_path.is_file() else None
            ),
            "raw_data_sha256": phase1_manifest.get("raw_data_sha256"),
        },
        "input_splits": {
            name: {"rows": int(len(frame)), "sha256": frame_digest(frame)}
            for name, frame in base_splits.items()
        },
        "generated_splits": {
            name: {"rows": int(len(frame)), "sha256": frame_digest(frame)}
            for name, frame in generated["splits"].items()
        },
        "model": {"path": str(model_path), "sha256": file_digest(model_path)},
        "prediction_artifact": {
            "path": str(artifact_path),
            "sha256": file_digest(artifact_path),
        },
        "phase4_report": {
            "path": phase4_report["artifacts"]["report"],
            "sha256": file_digest(phase4_report["artifacts"]["report"]),
        },
        "integration_report": {
            "path": str(report_path),
            "sha256": file_digest(report_path),
        },
        "metrics": {
            "validation_effect_rmse": effect_rmse,
            "validation_effect_rank_correlation": rank_correlation,
            "phase4_status": phase4_report.get("status"),
            "phase4_estimated_input_optimality_proven": phase4_report.get(
                "estimated_input_ilp_optimum", {}
            ).get("optimality_proven"),
        },
        "artifact_files_sha256": artifact_files,
        "decision_grade": False,
    }
    run_manifest["bundle_sha256"] = hashlib.sha256(
        json.dumps(run_manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    manifest_path.write_text(
        json.dumps(run_manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    result["run_manifest"] = str(manifest_path)
    return result

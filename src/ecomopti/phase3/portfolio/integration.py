"""End-to-end Version A integration: Phase 3 estimated tau -> Phase 4 economics."""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from ecomopti.phase3.research.estimators import MetaLearner
from ecomopti.phase3.research.scenarios import generate_scenario_splits
from .runner import _features
from .phase4_adapter import (
    build_estimated_prediction_artifact,
    write_estimated_prediction_artifact,
)


def run_phase3_to_phase4(
    base_splits: Mapping[str, pd.DataFrame],
    feature_names: Sequence[str],
    *,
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
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)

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
    estimated_tau = learner.effect(x_validation)

    artifact = build_estimated_prediction_artifact(
        validation,
        estimated_tau,
        split="val",
        source_commit=source_commit,
        model_name="{}-Learner".format(learner_name.upper()),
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
    )
    return {
        "status": "PHASE3_TO_PHASE4_ESTIMATED_SIMULATION_COMPLETE",
        "decision_grade": False,
        "scenario": scenario,
        "learner": learner_name.upper(),
        "estimand": "tau(x)=E[Y(1)-Y(0)|X=x]; negative means churn reduction",
        "validation_effect_rmse": effect_rmse,
        "validation_effect_rank_correlation": rank_correlation,
        "artifact_path": str(artifact_path),
        "artifact_type": "estimated_tau_with_known_synthetic_p0",
        "evidence_status": "estimated_effect_known_synthetic_baseline",
        "truth_usage": {
            "true_p0": "used only as known synthetic baseline input",
            "true_p1": "not included in Phase 4 artifact or optimizer",
            "true_tau": "post-hoc evaluation only",
        },
        "phase4": phase4_report,
        "limitations": [
            "The baseline probability is known simulator truth; treatment effect is estimated.",
            "This is a mixed-evidence engineering experiment, not a fully estimated real-world workflow.",
            "Treatment assignment, outcomes, effects, costs, and economic value are synthetic.",
            "The Phase 4 ILP is exact only conditional on estimated inputs; it is not a true oracle.",
            "Decision-grade targeting and real campaign use are not supported.",
        ],
    }

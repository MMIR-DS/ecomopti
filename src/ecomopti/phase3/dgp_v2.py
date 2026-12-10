"""Versioned semi-synthetic causal DGP v2 for Phase 3.

Historical Telco churn (E) is used only to fit a train-only risk ranking.
Treatment, six-month outcomes, effects, and economic values are synthetic.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


DGP_VERSION = "2.0"
SPLIT_SEEDS = {"train": 11, "val": 23, "test": 37}
FORBIDDEN_FEATURES = {
    "customerID", "E", "T", "A", "Y", "true_propensity",
    "true_p0", "true_p1", "true_delta_p", "true_effect_y1_minus_y0",
    "synthetic_value_at_risk", "synthetic_treatment_cost",
}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35.0, 35.0)))


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-8, 1.0 - 1e-8)
    return np.log(p / (1.0 - p))


def _calibrate_logit_offset(scores: np.ndarray, target: float) -> float:
    if not 0.0 < target < 1.0:
        raise ValueError("calibration target must be in (0, 1)")
    lo, hi = -30.0, 30.0
    for _ in range(100):
        mid = (lo + hi) / 2.0
        if float(_sigmoid(scores + mid).mean()) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def _numeric_features(frame: pd.DataFrame, feature_names: tuple[str, ...]) -> np.ndarray:
    missing = sorted(set(feature_names) - set(frame.columns))
    if missing:
        raise ValueError(f"missing Phase 1 feature columns: {missing}")
    values = frame.loc[:, list(feature_names)].to_numpy(dtype=float)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Phase 1 model features must be a finite numeric matrix")
    return values


def _fit_risk_model(train: pd.DataFrame, feature_names: tuple[str, ...],
                    baseline_target: float, seed: int):
    if "E" not in train:
        raise ValueError("training split must contain historical churn label E")
    y = train["E"].to_numpy(dtype=int)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("historical churn E must contain both classes in train")
    X = _numeric_features(train, feature_names)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(train), dtype=float)
    for fit_idx, hold_idx in splitter.split(X, y):
        model = LogisticRegression(max_iter=1500, solver="lbfgs")
        model.fit(X[fit_idx], y[fit_idx])
        oof[hold_idx] = model.predict_proba(X[hold_idx])[:, 1]
    offset = _calibrate_logit_offset(_logit(oof), baseline_target)
    full_model = LogisticRegression(max_iter=1500, solver="lbfgs")
    full_model.fit(X, y)
    return full_model, offset, oof


def _standardized_column(frame: pd.DataFrame, column: str,
                         fallback: np.ndarray, mean: float, scale: float) -> np.ndarray:
    if column in frame:
        values = frame[column].to_numpy(dtype=float)
    else:
        values = fallback
    return (values - mean) / scale


def _fit_dgp_parameters(train: pd.DataFrame, feature_names: tuple[str, ...],
                        assignment_rate: float, harmful_fraction: float):
    if not 0.0 < assignment_rate < 1.0:
        raise ValueError("assignment_rate must be in (0, 1)")
    if not 0.0 < harmful_fraction < 1.0:
        raise ValueError("harmful_fraction must be in (0, 1)")
    charges = train["MonthlyCharges"].to_numpy(dtype=float)
    tenure = train["tenure"].to_numpy(dtype=float)
    charge_mean, charge_scale = float(charges.mean()), max(float(charges.std()), 1.0)
    tenure_mean, tenure_scale = float(tenure.mean()), max(float(tenure.std()), 1.0)
    z_charge = (charges - charge_mean) / charge_scale
    z_tenure = (tenure - tenure_mean) / tenure_scale
    monthly = train.get("Contract_Month-to-month", pd.Series(np.zeros(len(train)))).to_numpy(dtype=float)
    assignment_score = -0.30 * z_tenure + 0.25 * z_charge + 0.20 * monthly
    assignment_intercept = _calibrate_logit_offset(
        np.log((np.clip((assignment_score - assignment_score.min()) /
                        max(float(np.ptp(assignment_score)), 1e-9), 1e-6, 1-1e-6)) /
               (1.0 - np.clip((assignment_score - assignment_score.min()) /
                        max(float(np.ptp(assignment_score)), 1e-9), 1e-6, 1-1e-6))),
        (assignment_rate - 0.10) / 0.50
    )
    # Assignment probability is bounded by construction in (0.10, 0.60).
    assignment_base = 0.10 + 0.50 * _sigmoid(assignment_score + assignment_intercept)
    # Recalibrate the bounded link itself to the requested train treatment rate.
    lo, hi = -30.0, 30.0
    for _ in range(100):
        mid = (lo + hi) / 2.0
        rate = float((0.10 + 0.50 * _sigmoid(assignment_score + mid)).mean())
        if rate < assignment_rate:
            lo = mid
        else:
            hi = mid
    assignment_intercept = (lo + hi) / 2.0

    response_score = 0.55 * z_tenure - 0.35 * z_charge + 0.20 * monthly
    # A fraction harmful_fraction is below the threshold; the remainder benefits.
    threshold = float(np.quantile(response_score, harmful_fraction))
    return {
        "charge_mean": charge_mean, "charge_scale": charge_scale,
        "tenure_mean": tenure_mean, "tenure_scale": tenure_scale,
        "assignment_intercept": assignment_intercept,
        "assignment_rate_target": assignment_rate,
        "harmful_fraction_target": harmful_fraction,
        "response_threshold": threshold,
        "effect_amplitude": 0.035,
        "assignment_coefficients": {"z_tenure": -0.30, "z_monthly_charges": 0.25,
                                    "monthly_contract": 0.20},
        "response_coefficients": {"z_tenure": 0.55, "z_monthly_charges": -0.35,
                                  "monthly_contract": 0.20},
    }


def generate_v2_splits(
    splits: Mapping[str, pd.DataFrame],
    output_dir: Path | str,
    *,
    seed: int = 20261210,
    baseline_target: float = 0.18,
    assignment_rate: float = 0.35,
    harmful_fraction: float = 0.35,
    contribution_margin_rate: float = 0.30,
    treatment_cost: float = 5.0,
) -> dict:
    """Generate ID-keyed train/val/test datasets under one frozen DGP.

    Baseline risk is calibrated on out-of-fold train-only historical churn
    scores. The same train-fitted risk model and calibration offset are used
    for validation/test. E and T never enter the uplift feature allowlist.
    """
    required = {"train", "val", "test"}
    if set(splits) != required:
        raise ValueError("splits must contain exactly train, val, and test")
    if not 0.0 < baseline_target < 1.0:
        raise ValueError("baseline_target must be in (0, 1)")
    if not 0.0 < contribution_margin_rate <= 1.0:
        raise ValueError("contribution_margin_rate must be in (0, 1]")
    if treatment_cost < 0.0:
        raise ValueError("treatment_cost must be non-negative")

    train = splits["train"].copy()
    for split_name, frame in splits.items():
        if "customerID" not in frame or frame["customerID"].isna().any():
            raise ValueError(f"{split_name}: customerID must be present and non-null")
        if frame["customerID"].astype(str).duplicated().any():
            raise ValueError(f"{split_name}: customerID must be unique")
        for required_col in ("MonthlyCharges", "tenure"):
            if required_col not in frame:
                raise ValueError(f"{split_name}: missing required source column {required_col}")

    feature_names = tuple(
        c for c in train.columns
        if c not in {"customerID", "E", "T", "Churn"}
    )
    if not feature_names or set(feature_names).intersection(FORBIDDEN_FEATURES):
        raise ValueError("invalid Phase 1 feature allowlist")
    for split_name, frame in splits.items():
        observed = tuple(c for c in frame.columns if c not in {"customerID", "E", "T", "Churn"})
        if observed != feature_names:
            raise ValueError(f"{split_name}: Phase 1 feature order/schema differs from train")
        _numeric_features(frame, feature_names)

    risk_model, risk_offset, train_oof_risk = _fit_risk_model(
        train, feature_names, baseline_target, 20261210
    )
    params = _fit_dgp_parameters(train, feature_names, assignment_rate, harmful_fraction)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    result = {}

    for split_name in ("train", "val", "test"):
        frame = splits[split_name].copy().reset_index(drop=True)
        X = _numeric_features(frame, feature_names)
        if split_name == "train":
            p0 = _sigmoid(_logit(train_oof_risk) + risk_offset)
        else:
            p0 = _sigmoid(_logit(risk_model.predict_proba(X)[:, 1]) + risk_offset)

        charges = frame["MonthlyCharges"].to_numpy(dtype=float)
        tenure = frame["tenure"].to_numpy(dtype=float)
        z_charge = (charges - params["charge_mean"]) / params["charge_scale"]
        z_tenure = (tenure - params["tenure_mean"]) / params["tenure_scale"]
        monthly = frame.get("Contract_Month-to-month", pd.Series(np.zeros(len(frame)))).to_numpy(dtype=float)

        assignment_score = (
            params["assignment_coefficients"]["z_tenure"] * z_tenure
            + params["assignment_coefficients"]["z_monthly_charges"] * z_charge
            + params["assignment_coefficients"]["monthly_contract"] * monthly
        )
        e = 0.10 + 0.50 * _sigmoid(assignment_score + params["assignment_intercept"])

        response_score = (
            params["response_coefficients"]["z_tenure"] * z_tenure
            + params["response_coefficients"]["z_monthly_charges"] * z_charge
            + params["response_coefficients"]["monthly_contract"] * monthly
        )
        delta_p = params["effect_amplitude"] * np.tanh(
            response_score - params["response_threshold"]
        )
        p1 = p0 - delta_p
        if (p0 <= 0.0).any() or (p0 >= 1.0).any() or (p1 < 0.0).any() or (p1 > 1.0).any():
            raise ValueError(f"{split_name}: invalid potential-outcome probabilities")

        split_seed = SPLIT_SEEDS[split_name]
        assignment_rng, outcome_rng = [
            np.random.default_rng(s) for s in np.random.SeedSequence([seed, split_seed]).generate_state(2)
        ]
        A = assignment_rng.binomial(1, e).astype(np.int8)
        observed_risk = np.where(A == 1, p1, p0)
        Y = outcome_rng.binomial(1, observed_risk).astype(np.int8)

        data = frame.loc[:, ["customerID", *feature_names]].copy()
        data["A"] = A
        data["Y"] = Y
        data["true_propensity"] = e
        data["true_p0"] = p0
        data["true_p1"] = p1
        data["true_delta_p"] = delta_p
        data["true_effect_y1_minus_y0"] = p1 - p0
        data["synthetic_value_at_risk"] = (
            charges * 6.0 * contribution_margin_rate
        )
        data["synthetic_treatment_cost"] = float(treatment_cost)
        data.to_csv(out / f"{split_name}_uplift.csv", index=False)
        result[split_name] = data

    dataset_hash = hashlib.sha256(
        "".join(str(splits[k]["customerID"].astype(str).tolist()) for k in ("train", "val", "test")).encode()
    ).hexdigest()
    manifest = {
        "dgp_version": DGP_VERSION,
        "seed": int(seed),
        "feature_names": list(feature_names),
        "dataset_customer_id_hash": dataset_hash,
        "baseline_risk": {
            "model": "train_only_logistic_regression",
            "calibration_method": "out_of_fold_train_logit_intercept",
            "target_mean": float(baseline_target),
            "achieved_train_mean": float(result["train"]["true_p0"].mean()),
            "calibration_offset": float(risk_offset),
        },
        "assignment": {
            "model": "bounded_covariate_logistic_bernoulli",
            "target_train_rate": float(assignment_rate),
            "achieved_train_rate": float(result["train"]["A"].mean()),
            "true_propensity_bounds": [
                float(result["train"]["true_propensity"].min()),
                float(result["train"]["true_propensity"].max()),
            ],
            "parameters": params,
        },
        "effect": {
            "estimand": "absolute_six_month_churn_probability_reduction_p0_minus_p1",
            "function": "0.035 * tanh(response_score - train_quantile_threshold)",
            "beneficial_fraction_train": float((result["train"]["true_delta_p"] > 0).mean()),
            "harmful_fraction_train": float((result["train"]["true_delta_p"] < 0).mean()),
        },
        "outcome": "Bernoulli(p1 if A=1 else p0); Y=1 means six-month churn",
        "economics": {
            "horizon_months": 6,
            "value_formula": "MonthlyCharges * 6 * synthetic_contribution_margin_rate",
            "contribution_margin_rate": float(contribution_margin_rate),
            "treatment_cost": float(treatment_cost),
            "unit": "synthetic_value_unit",
        },
        "random_streams": {"assignment_and_outcome": "independent SeedSequence streams by seed and split"},
        "truth_columns_excluded_from_features": sorted(FORBIDDEN_FEATURES),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"splits": result, "manifest": manifest}


def main():
    """Generate one reproducible v2 dataset for each Phase 1 split."""
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--baseline-target", type=float, default=0.18)
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase3/v2/processed"))
    args = parser.parse_args()
    splits = {
        name: pd.read_csv(Path("data/splits") / f"{name}.csv")
        for name in ("train", "val", "test")
    }
    generated = generate_v2_splits(
        splits, args.output, seed=args.seed, baseline_target=args.baseline_target
    )
    print(json.dumps(generated["manifest"], indent=2))


if __name__ == "__main__":
    main()

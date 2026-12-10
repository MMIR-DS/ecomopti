"""Stage C v3: DGP-parameter variation, honest baselines, and absolute-value bootstrap."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

from ecomopti.phase3.dgp_v3 import ECONOMIC_SCENARIOS, generate_v3_splits


def _fit_model(train: pd.DataFrame, features: list[str], seed: int, kind: str):
    x = train[features].to_numpy(dtype=float)
    a = train["A"].to_numpy(dtype=float)
    y = train["Y"].to_numpy(dtype=float)
    if kind == "hgb_s":
        model = HistGradientBoostingRegressor(
            learning_rate=0.06, max_iter=100, max_leaf_nodes=7,
            l2_regularization=1.0, early_stopping=False, random_state=seed,
        )
        model.fit(np.column_stack([x, a]), y)
        return model
    if kind == "interaction_logistic":
        design = np.column_stack([x, a, x * a[:, None]])
        model = LogisticRegression(C=0.5, max_iter=2000, solver="lbfgs")
        model.fit(design, y.astype(int))
        return model
    raise ValueError(f"unknown model kind: {kind}")


def _predict_benefit(model, frame: pd.DataFrame, features: list[str], kind: str) -> np.ndarray:
    x = frame[features].to_numpy(dtype=float)
    if kind == "hgb_s":
        y1 = model.predict(np.column_stack([x, np.ones(len(x))]))
        y0 = model.predict(np.column_stack([x, np.zeros(len(x))]))
    else:
        y1 = model.predict_proba(np.column_stack([x, np.ones(len(x)), x]))[:, 1]
        y0 = model.predict_proba(np.column_stack([x, np.zeros(len(x)), np.zeros_like(x)]))[:, 1]
    return np.asarray(y0 - y1, dtype=float)


def _select(score: np.ndarray, fraction: float, *, require_positive: bool = True) -> np.ndarray:
    values = np.asarray(score, dtype=float)
    if not 0 < fraction <= 1 or not np.isfinite(values).all():
        raise ValueError("fraction must be in (0, 1] and scores finite")
    selected = np.zeros(len(values), dtype=bool)
    cap = int(np.floor(len(values) * fraction))
    eligible = np.flatnonzero(values > 0) if require_positive else np.arange(len(values))
    if cap and len(eligible):
        order = eligible[np.argsort(-values[eligible], kind="mergesort")]
        selected[order[:cap]] = True
    return selected


def _net_values(frame: pd.DataFrame) -> np.ndarray:
    return frame["true_incremental_net_value"].to_numpy(dtype=float)


def _policy_value(frame: pd.DataFrame, selected: np.ndarray) -> float:
    return float(_net_values(frame)[selected].sum())


def _risk_priority(frame: pd.DataFrame) -> np.ndarray:
    # Oracle diagnostic: true_p0 is known DGP truth, not an operational prediction.
    # This ranks baseline risk times value-at-risk; it is not a treatment-effect estimate.
    return frame["true_p0"].to_numpy(dtype=float) * frame["synthetic_value_at_risk"].to_numpy(dtype=float)


def _random_policy_summary(frame: pd.DataFrame, fraction: float, draws: int, seed: int) -> dict:
    """Estimate a fixed-capacity random-targeting baseline over repeated draws."""
    if draws < 2:
        raise ValueError("random policy requires at least two draws")
    rng = np.random.default_rng(seed)
    cap = int(np.floor(len(frame) * fraction))
    net = _net_values(frame)
    values = []
    for _ in range(draws):
        selected = np.zeros(len(frame), dtype=bool)
        if cap:
            selected[rng.choice(len(frame), size=cap, replace=False)] = True
        values.append(float(net[selected].sum()))
    return _mean_ci(values)


def _mean_ci(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    if len(arr) < 2 or not np.isfinite(arr).all():
        raise ValueError("at least two finite replicate values are required")
    mean = float(arr.mean())
    half = float(t.ppf(0.975, len(arr) - 1) * arr.std(ddof=1) / np.sqrt(len(arr)))
    return {"mean": mean, "ci95_lower": mean - half, "ci95_upper": mean + half, "n": int(len(arr))}


def _percentile_ci(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    if len(arr) < 2 or not np.isfinite(arr).all():
        raise ValueError("at least two finite bootstrap values are required")
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return {"mean": float(arr.mean()), "median": float(np.median(arr)),
            "ci95_lower": float(lo), "ci95_upper": float(hi), "n": int(len(arr)),
            "interval": "95% percentile bootstrap"}


def _calibration_summary(benefit: np.ndarray, truth: np.ndarray) -> dict:
    order = np.argsort(-benefit, kind="mergesort")
    top = order[:max(1, int(np.ceil(len(order) * 0.10)))]
    predicted = float(np.mean(benefit[top]))
    observed = float(np.mean(truth[top]))
    return {"top_decile_predicted_benefit": predicted,
            "top_decile_true_benefit": observed,
            "top_decile_calibration_gap": predicted - observed}


def _bootstrap_policy(train, evaluation, features, kind, fraction, reps, seed):
    rng = np.random.default_rng(seed)
    absolute, versus_risk = [], []
    n_train, n_eval = len(train), len(evaluation)
    for rep in range(reps):
        train_idx = rng.integers(0, n_train, n_train)
        eval_idx = rng.integers(0, n_eval, n_eval)
        boot_train = train.iloc[train_idx].reset_index(drop=True)
        boot_eval = evaluation.iloc[eval_idx].reset_index(drop=True)
        model = _fit_model(boot_train, features, seed + rep + 1, kind)
        benefit = _predict_benefit(model, boot_eval, features, kind)
        selected = _select(benefit * boot_eval["synthetic_value_at_risk"].to_numpy()
                           - boot_eval["synthetic_treatment_cost"].to_numpy(), fraction)
        risk_selected = _select(_risk_priority(boot_eval), fraction, require_positive=False)
        model_value = _policy_value(boot_eval, selected)
        risk_value = _policy_value(boot_eval, risk_selected)
        absolute.append(model_value)
        versus_risk.append(model_value - risk_value)
    return {"absolute_net_value": _percentile_ci(absolute),
            "net_value_delta_vs_risk_priority": _percentile_ci(versus_risk)}


def run_benchmark(
    phase1_splits: dict[str, pd.DataFrame],
    output_dir: Path | str,
    *,
    seeds: int = 30,
    bootstrap_replicates: int = 500,
    random_draws: int = 1000,
    fraction: float = 0.20,
    baseline_target: float = 0.18,
    economic_scenario: str = "reference_infeasible",
):
    if seeds < 2 or bootstrap_replicates < 0 or random_draws < 2:
        raise ValueError("seeds >= 2, bootstrap_replicates >= 0, and random_draws >= 1 required")
    if economic_scenario not in ECONOMIC_SCENARIOS:
        raise ValueError(f"unknown economic scenario: {economic_scenario}")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    validation_rows, test_rows, calibration_rows = [], [], []
    model_kinds = ("hgb_s", "interaction_logistic")
    validation_values = {kind: [] for kind in model_kinds}
    cached = {}

    # Phase 1: compare candidates on validation only. The test split is not scored here.
    for index in range(seeds):
        random_seed, dgp_seed = 10000 + index, 30000 + index
        generated = generate_v3_splits(
            phase1_splits, out / f"seed_{random_seed}",
            random_seed=random_seed, dgp_seed=dgp_seed,
            economic_scenario=economic_scenario, baseline_target=baseline_target,
        )["splits"]
        train, val = generated["train"], generated["val"]
        random_summary = _random_policy_summary(
            val, fraction, random_draws, random_seed + 500000
        )
        features = [c for c in train.columns if c not in {
            "customerID", "A", "Y", "true_propensity", "true_p0", "true_p1",
            "true_delta_p", "true_effect_y1_minus_y0", "synthetic_value_at_risk",
            "synthetic_treatment_cost", "true_incremental_net_value",
        }]
        cached[index] = (generated, features)
        for kind in model_kinds:
            model = _fit_model(train, features, random_seed, kind)
            benefit = _predict_benefit(model, val, features, kind)
            score = benefit * val["synthetic_value_at_risk"].to_numpy() - val["synthetic_treatment_cost"].to_numpy()
            selected = _select(score, fraction)
            risk_selected = _select(_risk_priority(val), fraction, require_positive=False)
            value = _policy_value(val, selected)
            validation_values[kind].append(value)
            calibration = _calibration_summary(benefit, val["true_delta_p"].to_numpy())
            calibration_rows.append({"seed": random_seed, "split": "val", "model": kind, **calibration})
            validation_rows.append({
                "seed": random_seed, "split": "val", "model": kind,
                "absolute_net_value": value,
                "net_value_delta_vs_risk_priority": value - _policy_value(val, risk_selected),
                "random_policy_value": random_summary["mean"],
                "net_value_delta_vs_random": value - random_summary["mean"],
                "oracle_net_value": _policy_value(
                    val, _select(_net_values(val), fraction)
                ),
                "cate_rmse": float(np.sqrt(np.mean((benefit - val["true_delta_p"].to_numpy()) ** 2))),
                **calibration,
            })

    selected_kind = max(model_kinds, key=lambda kind: float(np.mean(validation_values[kind])))

    # Phase 2: evaluate only the validation-selected model on the locked test split.
    for index in range(seeds):
        generated, features = cached[index]
        train, test = generated["train"], generated["test"]
        random_seed = 10000 + index
        model = _fit_model(train, features, random_seed, selected_kind)
        random_summary = _random_policy_summary(
            test, fraction, random_draws, random_seed + 600000
        )
        benefit = _predict_benefit(model, test, features, selected_kind)
        score = benefit * test["synthetic_value_at_risk"].to_numpy() - test["synthetic_treatment_cost"].to_numpy()
        selected = _select(score, fraction)
        risk_selected = _select(_risk_priority(test), fraction, require_positive=False)
        value = _policy_value(test, selected)
        calibration = _calibration_summary(benefit, test["true_delta_p"].to_numpy())
        calibration_rows.append({"seed": random_seed, "split": "test", "model": selected_kind, **calibration})
        test_rows.append({
            "seed": random_seed, "split": "test", "model": selected_kind,
            "absolute_net_value": value,
            "net_value_delta_vs_risk_priority": value - _policy_value(test, risk_selected),
            "random_policy_value": random_summary["mean"],
            "net_value_delta_vs_random": value - random_summary["mean"],
            "oracle_net_value": _policy_value(test, _select(_net_values(test), fraction)),
            "cate_rmse": float(np.sqrt(np.mean((benefit - test["true_delta_p"].to_numpy()) ** 2))),
            **calibration,
        })

    validation_df, test_df = pd.DataFrame(validation_rows), pd.DataFrame(test_rows)
    validation_df.to_csv(out / "validation_model_comparison.csv", index=False)
    test_df.to_csv(out / "locked_test_metrics.csv", index=False)
    pd.DataFrame(calibration_rows).to_csv(out / "top_decile_calibration.csv", index=False)

    summary = {
        "dgp_version": "3.0",
        "economic_scenario": economic_scenario,
        "random_draws_per_seed_and_split": random_draws,
        "selected_model_from_validation_only": selected_kind,
        "candidate_validation_summary": {
            kind: {
                "absolute_net_value": _mean_ci(
                    validation_df.loc[validation_df["model"] == kind, "absolute_net_value"].tolist()
                ),
                "mean_cate_rmse": float(validation_df.loc[validation_df["model"] == kind, "cate_rmse"].mean()),
                "mean_top_decile_calibration_gap": float(validation_df.loc[
                    validation_df["model"] == kind, "top_decile_calibration_gap"
                ].mean()),
            } for kind in model_kinds
        },
        "validation": {
            "absolute_net_value": _mean_ci(validation_df.loc[
                validation_df["model"] == selected_kind, "absolute_net_value"
            ].tolist()),
            "net_value_delta_vs_risk_priority": _mean_ci(validation_df.loc[
                validation_df["model"] == selected_kind, "net_value_delta_vs_risk_priority"
            ].tolist()),
            "random_policy_value": _mean_ci(validation_df.loc[
                validation_df["model"] == selected_kind, "random_policy_value"
            ].tolist()),
            "net_value_delta_vs_random": _mean_ci(validation_df.loc[
                validation_df["model"] == selected_kind, "net_value_delta_vs_random"
            ].tolist()),
            "mean_cate_rmse": float(validation_df.loc[
                validation_df["model"] == selected_kind, "cate_rmse"
            ].mean()),
            "mean_top_decile_calibration_gap": float(validation_df.loc[
                validation_df["model"] == selected_kind, "top_decile_calibration_gap"
            ].mean()),
        },
        "test": {
            "absolute_net_value": _mean_ci(test_df["absolute_net_value"].tolist()),
            "net_value_delta_vs_risk_priority": _mean_ci(test_df["net_value_delta_vs_risk_priority"].tolist()),
            "random_policy_value": _mean_ci(test_df["random_policy_value"].tolist()),
            "net_value_delta_vs_random": _mean_ci(test_df["net_value_delta_vs_random"].tolist()),
            "mean_cate_rmse": float(test_df["cate_rmse"].mean()),
            "mean_top_decile_calibration_gap": float(test_df["top_decile_calibration_gap"].mean()),
        },
        "bootstrap": {},
        "decision": {
            "no_action_value": 0.0,
            "capacity_fraction_is_maximum_not_quota": True,
            "risk_only_is_risk_times_value_ranking_not_predicted_treatment_benefit": True,
            "risk_priority_uses_known_dgp_true_p0_oracle": True,
            "random_targeting_is_fixed_capacity_diagnostic": True,
            "test_model_selected_using_validation_only": True,
            "dgp_seed_varies_response_parameters": True,
            "covariate_rows_remain_fixed": True,
            "scientific_decision_use": "NO-GO",
            "reason": "A GO requires positive lower 95% bounds for absolute net value and superiority to the risk-priority comparator on both validation and locked test, plus positive absolute-value and relative-value bootstrap lower bounds.",
        },
    }

    if bootstrap_replicates:
        fixed = generate_v3_splits(
            phase1_splits, out / "bootstrap_fixed_dgp",
            random_seed=81001, dgp_seed=91001,
            economic_scenario=economic_scenario, baseline_target=baseline_target,
        )["splits"]
        features = [c for c in fixed["train"].columns if c not in {
            "customerID", "A", "Y", "true_propensity", "true_p0", "true_p1",
            "true_delta_p", "true_effect_y1_minus_y0", "synthetic_value_at_risk",
            "synthetic_treatment_cost", "true_incremental_net_value",
        }]
        summary["bootstrap"] = {
            split: _bootstrap_policy(
                fixed["train"], fixed[split], features, selected_kind,
                fraction, bootstrap_replicates, 82000 + (0 if split == "val" else 1),
            ) for split in ("val", "test")
        }

    def positive_lower(section, key):
        return section[key]["ci95_lower"] > 0.0

    seed_gate = all(
        positive_lower(summary[split], "absolute_net_value")
        and positive_lower(summary[split], "net_value_delta_vs_risk_priority")
        for split in ("validation", "test")
    )
    bootstrap_gate = bool(bootstrap_replicates) and all(
        positive_lower(summary["bootstrap"][split], "absolute_net_value")
        and positive_lower(summary["bootstrap"][split], "net_value_delta_vs_risk_priority")
        for split in ("val", "test")
    )
    summary["decision"]["seed_level_gate"] = "GO" if seed_gate else "NO-GO"
    summary["decision"]["bootstrap_gate"] = (
        "NOT RUN" if not bootstrap_replicates else ("GO" if bootstrap_gate else "NO-GO")
    )
    summary["decision"]["scientific_decision_use"] = "GO" if seed_gate and bootstrap_gate else "NO-GO"
    if seed_gate and bootstrap_gate:
        summary["decision"]["decision_reason"] = "All predeclared absolute and relative gates pass."
    elif not bootstrap_replicates:
        summary["decision"]["decision_reason"] = "Bootstrap validation was not run; GO is unavailable."
    else:
        summary["decision"]["decision_reason"] = (
            "At least one predeclared absolute-value or relative-value lower confidence bound is not positive."
        )
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    parser.add_argument("--random-draws", type=int, default=1000)
    parser.add_argument("--fraction", type=float, default=0.20)
    parser.add_argument("--economic-scenario", choices=sorted(ECONOMIC_SCENARIOS), default="reference_infeasible")
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase3/v3/benchmark"))
    args = parser.parse_args()
    splits = {
        name: pd.read_csv(Path("data/splits") / f"{name}.csv")
        for name in ("train", "val", "test")
    }
    result = run_benchmark(
        splits, args.output, seeds=args.seeds,
        bootstrap_replicates=args.bootstrap_replicates,
        random_draws=args.random_draws,
        fraction=args.fraction, economic_scenario=args.economic_scenario,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
"""Repeated-seed Stage C v2 validation.

Primary estimand: true synthetic expected net value under a fixed 20% customer
capacity. Negative model-minus-risk differences are not expected here: positive
means uplift policy is better than risk-only. Test is reported only after the
validation protocol is frozen; it is never used for model selection.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from ecomopti.phase3.dgp_v2 import generate_v2_splits
from ecomopti.contracts import validate_customer_ids


def _model(seed: int) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="squared_error", learning_rate=0.06, max_iter=100,
        max_leaf_nodes=7, l2_regularization=1.0, early_stopping=False,
        random_state=seed,
    )


def _fit_s_learner(train: pd.DataFrame, features: list[str], seed: int):
    X = train[features].to_numpy(dtype=float)
    A = train["A"].to_numpy(dtype=int)
    Y = train["Y"].to_numpy(dtype=float)
    model = _model(seed)
    model.fit(np.column_stack([X, A]), Y)
    return model


def _predict_s(model, frame: pd.DataFrame, features: list[str]) -> np.ndarray:
    X = frame[features].to_numpy(dtype=float)
    return model.predict(np.column_stack([X, np.ones(len(X))])) - model.predict(
        np.column_stack([X, np.zeros(len(X))])
    )


def _fit_dr_learner(train: pd.DataFrame, features: list[str], seed: int):
    X = train[features].to_numpy(dtype=float)
    A = train["A"].to_numpy(dtype=int)
    Y = train["Y"].to_numpy(dtype=float)
    if min(int((A == 0).sum()), int((A == 1).sum())) < 10:
        raise ValueError("insufficient treatment-arm observations for DR cross-fitting")

    pseudo = np.zeros(len(train), dtype=float)
    propensity = np.zeros(len(train), dtype=float)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for fit_idx, hold_idx in splitter.split(X, A):
        x_fit, a_fit, y_fit = X[fit_idx], A[fit_idx], Y[fit_idx]
        x_hold, a_hold, y_hold = X[hold_idx], A[hold_idx], Y[hold_idx]
        if len(np.unique(a_fit)) != 2:
            raise ValueError("cross-fit fold lacks one treatment arm")
        prop = LogisticRegression(max_iter=1000, solver="lbfgs")
        prop.fit(x_fit, a_fit)
        e_hat = np.clip(prop.predict_proba(x_hold)[:, 1], 0.05, 0.95)
        m0, m1 = _model(seed + 101), _model(seed + 211)
        m0.fit(x_fit[a_fit == 0], y_fit[a_fit == 0])
        m1.fit(x_fit[a_fit == 1], y_fit[a_fit == 1])
        mu0, mu1 = m0.predict(x_hold), m1.predict(x_hold)
        pseudo[hold_idx] = (
            mu1 - mu0
            + a_hold * (y_hold - mu1) / e_hat
            - (1 - a_hold) * (y_hold - mu0) / (1.0 - e_hat)
        )
        propensity[hold_idx] = e_hat

    final = _model(seed + 307)
    final.fit(X, pseudo)
    return final, {
        "pseudo_outcome_mean": float(pseudo.mean()),
        "pseudo_outcome_std": float(pseudo.std()),
        "estimated_propensity_truncation_fraction": float(
            ((propensity <= 0.0500001) | (propensity >= 0.9499999)).mean()
        ),
    }


def _select(score: np.ndarray, fraction: float) -> np.ndarray:
    """Select up to the capacity cap, but never select negative-net candidates."""
    values = np.asarray(score, dtype=float)
    if not 0.0 < fraction <= 1.0:
        raise ValueError("capacity fraction must be in (0, 1]")
    selected = np.zeros(len(values), dtype=bool)
    cap = int(np.floor(len(values) * fraction))
    if cap == 0:
        return selected
    eligible = np.flatnonzero(values > 0.0)
    if len(eligible) == 0:
        return selected
    order = eligible[np.argsort(-values[eligible], kind="mergesort")]
    selected[order[:min(cap, len(order))]] = True
    return selected


def _value(frame: pd.DataFrame, selected: np.ndarray) -> float:
    true_net = (
        frame["true_delta_p"].to_numpy(dtype=float)
        * frame["synthetic_value_at_risk"].to_numpy(dtype=float)
        - frame["synthetic_treatment_cost"].to_numpy(dtype=float)
    )
    return float(true_net[selected].sum())


def _policy_scores(frame: pd.DataFrame, benefit: np.ndarray) -> np.ndarray:
    value = frame["synthetic_value_at_risk"].to_numpy(dtype=float)
    cost = frame["synthetic_treatment_cost"].to_numpy(dtype=float)
    return benefit * value - cost


def _one_split(frame, benefit, fraction):
    return _value(frame, _select(_policy_scores(frame, benefit), fraction))


def _random_value_distribution(frame, fraction, draws, seed):
    rng = np.random.default_rng(seed)
    n = len(frame)
    k = max(1, int(np.floor(n * fraction)))
    values = (
        frame["true_delta_p"].to_numpy(dtype=float)
        * frame["synthetic_value_at_risk"].to_numpy(dtype=float)
        - frame["synthetic_treatment_cost"].to_numpy(dtype=float)
    )
    # A random full-capacity allocation may be rejected in favor of no action
    # when its total expected net value is negative.
    return np.asarray([max(float(values[rng.choice(n, size=k, replace=False)].sum()), 0.0)
                       for _ in range(draws)], dtype=float)


def _mean_ci(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    mean = float(arr.mean())
    sem = float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
    half = float(t.ppf(0.975, len(arr) - 1) * sem) if len(arr) > 1 else float("nan")
    return {"mean": mean, "ci95_lower": mean - half, "ci95_upper": mean + half}


def _percentile_ci(values: list[float]) -> dict:
    """Percentile interval for customer-bootstrap replicate estimates."""
    arr = np.asarray(values, dtype=float)
    lower, upper = np.percentile(arr, [2.5, 97.5])
    return {
        "mean": float(arr.mean()),
        "ci95_lower": float(lower),
        "ci95_upper": float(upper),
        "interval_method": "percentile",
    }


def _quantile_groups(values: np.ndarray, bins: int) -> pd.Series:
    groups = pd.qcut(pd.Series(np.asarray(values, dtype=float)), q=bins,
                     labels=False, duplicates="drop")
    return groups.fillna(0).astype(int)


def _effect_rank_metrics(predicted_benefit: np.ndarray, true_benefit: np.ndarray) -> dict:
    """Oracle-effect AUUC/Qini: ranking quality measured against known CATE truth."""
    predicted = np.asarray(predicted_benefit, dtype=float)
    truth = np.asarray(true_benefit, dtype=float)
    order = np.argsort(-predicted, kind="mergesort")
    x = np.concatenate(([0.0], np.arange(1, len(truth) + 1) / len(truth)))
    gain = np.concatenate(([0.0], np.cumsum(truth[order]) / len(truth)))
    auuc = float(np.sum((gain[:-1] + gain[1:]) * 0.5 * np.diff(x)))
    random_area = float(0.5 * truth.mean())
    return {"true_effect_auuc": auuc, "true_effect_qini": auuc - random_area}


def _calibration_rows(frame, benefit, model_name, seed, split_name):
    groups = _quantile_groups(benefit, 10)
    work = pd.DataFrame({
        "bin": groups,
        "predicted_benefit": np.asarray(benefit, dtype=float),
        "true_benefit": frame["true_delta_p"].to_numpy(dtype=float),
    })
    rows = []
    for bin_id, group in work.groupby("bin", sort=True):
        rows.append({
            "seed": seed, "split": split_name, "model": model_name,
            "effect_bin": int(bin_id), "n": int(len(group)),
            "mean_predicted_delta_p": float(group["predicted_benefit"].mean()),
            "mean_true_delta_p": float(group["true_benefit"].mean()),
            "calibration_gap": float(group["predicted_benefit"].mean() - group["true_benefit"].mean()),
        })
    return rows


def _subgroup_rows(frame, benefit, model_name, seed, split_name):
    groups = _quantile_groups(frame["true_p0"].to_numpy(dtype=float), 4)
    work = pd.DataFrame({
        "risk_quartile": groups,
        "predicted_benefit": np.asarray(benefit, dtype=float),
        "true_benefit": frame["true_delta_p"].to_numpy(dtype=float),
    })
    rows = []
    for group_id, group in work.groupby("risk_quartile", sort=True):
        error = group["predicted_benefit"].to_numpy() - group["true_benefit"].to_numpy()
        rows.append({
            "seed": seed, "split": split_name, "model": model_name,
            "baseline_risk_quartile": int(group_id), "n": int(len(group)),
            "mean_true_delta_p": float(group["true_benefit"].mean()),
            "mean_predicted_delta_p": float(group["predicted_benefit"].mean()),
            "cate_rmse": float(np.sqrt(np.mean(error ** 2))),
            "cate_bias": float(error.mean()),
        })
    return rows


def _bootstrap_s_policy(train, evaluation, features, fraction, reps, seed):
    rng = np.random.default_rng(seed)
    differences = []
    n_train, n_eval = len(train), len(evaluation)
    risk_score = _policy_scores(evaluation, evaluation["true_p0"].to_numpy(dtype=float))
    risk_value = _value(evaluation, _select(risk_score, fraction))
    for rep in range(reps):
        train_idx = rng.integers(0, n_train, n_train)
        eval_idx = rng.integers(0, n_eval, n_eval)
        boot_train = train.iloc[train_idx].reset_index(drop=True)
        boot_eval = evaluation.iloc[eval_idx].reset_index(drop=True)
        model = _fit_s_learner(boot_train, features, seed + rep + 1)
        benefit = -_predict_s(model, boot_eval, features)
        differences.append(_one_split(boot_eval, benefit, fraction) - _value(
            boot_eval,
            _select(_policy_scores(boot_eval, boot_eval["true_p0"].to_numpy(dtype=float)), fraction)
        ))
    return differences


def run_benchmark(
    phase1_splits: dict[str, pd.DataFrame],
    output_dir: Path,
    *,
    seeds: int = 30,
    bootstrap_replicates: int = 500,
    random_draws: int = 1000,
    fraction: float = 0.20,
    baseline_target: float = 0.18,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    seed_rows = []
    bootstrap = {"val": [], "test": []}
    dr_diagnostics = []
    calibration_rows = []
    subgroup_rows = []
    overlap_rows = []
    for index in range(seeds):
        seed = 10000 + index
        generated = generate_v2_splits(
            phase1_splits, output_dir / f"seed_{seed}",
            seed=seed, baseline_target=baseline_target,
        )["splits"]
        train, val, test = generated["train"], generated["val"], generated["test"]
        # Feature lineage is the generated manifest, not dataframe column guessing.
        manifest = json.loads((output_dir / f"seed_{seed}" / "manifest.json").read_text())
        features = manifest["feature_names"]

        s_model = _fit_s_learner(train, features, seed)
        dr_model, dr_diag = _fit_dr_learner(train, features, seed)
        dr_diagnostics.append({"seed": seed, **dr_diag})

        for split_name, frame in (("val", val), ("test", test)):
            customer_ids = validate_customer_ids(
                frame["customerID"].astype(str).tolist()
            )
            s_tau_hat = _predict_s(s_model, frame, features)
            dr_tau_hat = dr_model.predict(frame[features].to_numpy(dtype=float))
            s_benefit = -s_tau_hat
            dr_benefit = -dr_tau_hat
            risk_benefit = frame["true_p0"].to_numpy(dtype=float)
            oracle_benefit = frame["true_delta_p"].to_numpy(dtype=float)
            s_value = _one_split(frame, s_benefit, fraction)
            dr_value = _one_split(frame, dr_benefit, fraction)
            risk_value = _one_split(frame, risk_benefit, fraction)
            oracle_value = _one_split(frame, oracle_benefit, fraction)
            prediction_dir = output_dir / "predictions"
            prediction_dir.mkdir(parents=True, exist_ok=True)
            s_score = _policy_scores(frame, s_benefit)
            dr_score = _policy_scores(frame, dr_benefit)
            risk_score = _policy_scores(frame, risk_benefit)
            oracle_score = _policy_scores(frame, oracle_benefit)
            prediction_table = pd.DataFrame({
                "customerID": list(customer_ids),
                "s_learner_tau_hat_y1_minus_y0": s_tau_hat,
                "s_learner_predicted_delta_p": s_benefit,
                "s_learner_expected_net_value": s_score,
                "s_learner_selected": _select(s_score, fraction),
                "dr_learner_tau_hat_y1_minus_y0": dr_tau_hat,
                "dr_learner_predicted_delta_p": dr_benefit,
                "dr_learner_expected_net_value": dr_score,
                "dr_learner_selected": _select(dr_score, fraction),
                "risk_only_expected_net_value": risk_score,
                "risk_only_selected": _select(risk_score, fraction),
                "oracle_expected_net_value": oracle_score,
                "oracle_selected": _select(oracle_score, fraction),
                "synthetic_value_at_risk": frame["synthetic_value_at_risk"].to_numpy(dtype=float),
                "synthetic_treatment_cost": frame["synthetic_treatment_cost"].to_numpy(dtype=float),
                "true_p0": frame["true_p0"].to_numpy(dtype=float),
                "true_p1": frame["true_p1"].to_numpy(dtype=float),
                "true_delta_p": frame["true_delta_p"].to_numpy(dtype=float),
                "true_effect_y1_minus_y0": frame["true_effect_y1_minus_y0"].to_numpy(dtype=float),
                "true_propensity": frame["true_propensity"].to_numpy(dtype=float),
            })
            prediction_table.to_csv(
                prediction_dir / f"seed_{seed}_{split_name}.csv", index=False
            )
            random_values = _random_value_distribution(
                frame, fraction, random_draws, seed + (0 if split_name == "val" else 50000)
            )
            propensity_truth = frame["true_propensity"].to_numpy(dtype=float)
            overlap_rows.append({
                "seed": seed, "split": split_name, "n": int(len(frame)),
                "true_propensity_min": float(propensity_truth.min()),
                "true_propensity_max": float(propensity_truth.max()),
                "true_propensity_mean": float(propensity_truth.mean()),
                "fraction_within_0_10_0_60": float(((propensity_truth >= 0.10) & (propensity_truth <= 0.60)).mean()),
            })
            for model_name, benefit, policy_value in (
                ("s_learner", s_benefit, s_value),
                ("dr_learner", dr_benefit, dr_value),
            ):
                rho = spearmanr(benefit, frame["true_delta_p"].to_numpy(dtype=float)).statistic
                true = frame["true_delta_p"].to_numpy(dtype=float)
                rank_metrics = _effect_rank_metrics(benefit, true)
                calibration_rows.extend(_calibration_rows(frame, benefit, model_name, seed, split_name))
                subgroup_rows.extend(_subgroup_rows(frame, benefit, model_name, seed, split_name))
                row = {
                    "seed": seed, "split": split_name, "model": model_name,
                    "cate_rmse": float(np.sqrt(np.mean((benefit - true) ** 2))),
                    "cate_mae": float(np.mean(np.abs(benefit - true))),
                    "cate_bias": float(np.mean(benefit - true)),
                    "cate_rank_spearman": float(rho),
                    **rank_metrics,
                    "policy_value": policy_value,
                    "risk_only_value": risk_value,
                    "random_mean_value": float(random_values.mean()),
                    "oracle_value": oracle_value,
                    "policy_delta_vs_risk": policy_value - risk_value,
                }
                seed_rows.append(row)
    seed_df = pd.DataFrame(seed_rows)
    if bootstrap_replicates:
        # One predeclared fixed-DGP customer bootstrap per split; 500 replicates
        # means 500 total per split, not 500 multiplied by the randomization seeds.
        bootstrap_seed = 10000
        fixed = generate_v2_splits(
            phase1_splits, output_dir / f"bootstrap_seed_{bootstrap_seed}",
            seed=bootstrap_seed, baseline_target=baseline_target,
        )["splits"]
        fixed_train = fixed["train"]
        fixed_features = json.loads((output_dir / f"bootstrap_seed_{bootstrap_seed}" / "manifest.json").read_text())["feature_names"]
        bootstrap["val"] = _bootstrap_s_policy(
            fixed_train, fixed["val"], fixed_features, fraction,
            bootstrap_replicates, bootstrap_seed + 100000
        )
        bootstrap["test"] = _bootstrap_s_policy(
            fixed_train, fixed["test"], fixed_features, fraction,
            bootstrap_replicates, bootstrap_seed + 200000
        )
    seed_df.to_csv(output_dir / "seed_metrics.csv", index=False)
    pd.DataFrame(dr_diagnostics).to_csv(output_dir / "dr_nuisance_diagnostics.csv", index=False)
    pd.DataFrame(calibration_rows).to_csv(output_dir / "calibration_bins.csv", index=False)
    pd.DataFrame(subgroup_rows).to_csv(output_dir / "subgroup_metrics.csv", index=False)
    pd.DataFrame(overlap_rows).to_csv(output_dir / "overlap_diagnostics.csv", index=False)
    summary = {}
    for split in ("val", "test"):
        summary[split] = {}
        for model_name in ("s_learner", "dr_learner"):
            subset = seed_df[(seed_df["split"] == split) & (seed_df["model"] == model_name)]
            delta = subset["policy_delta_vs_risk"].tolist()
            summary[split][model_name] = {
                "policy_delta_vs_risk": _mean_ci(delta),
                "true_policy_net_value": _mean_ci(subset["policy_value"].tolist()),
                "oracle_net_value": _mean_ci(subset["oracle_value"].tolist()),
                "mean_cate_rmse": float(subset["cate_rmse"].mean()),
                "mean_cate_mae": float(subset["cate_mae"].mean()),
                "mean_cate_bias": float(subset["cate_bias"].mean()),
                "mean_rank_spearman": float(subset["cate_rank_spearman"].mean()),
                "mean_true_effect_auuc": float(subset["true_effect_auuc"].mean()),
                "mean_true_effect_qini": float(subset["true_effect_qini"].mean()),
                "mean_policy_value": float(subset["policy_value"].mean()),
                "mean_random_value": float(subset["random_mean_value"].mean()),
                "mean_oracle_value": float(subset["oracle_value"].mean()),
            }

    if bootstrap_replicates:
        summary["customer_bootstrap_s_learner"] = {
            split: _percentile_ci(values) for split, values in bootstrap.items()
        }
    primary = all(
        summary[split]["s_learner"]["policy_delta_vs_risk"]["ci95_lower"] > 0.0
        for split in ("val", "test")
    )
    bootstrap_gate = bool(bootstrap_replicates) and all(
        summary["customer_bootstrap_s_learner"][split]["ci95_lower"] > 0.0
        for split in ("val", "test")
    )
    absolute_net_gate = all(
        summary[split]["s_learner"]["true_policy_net_value"]["ci95_lower"] > 0.0
        for split in ("val", "test")
    )
    summary["decision"] = {
        "primary_30_seed_policy_gate": "GO" if primary else "NO-GO",
        "customer_bootstrap_gate": "GO" if bootstrap_gate else "NO-GO / NOT RUN",
        "customer_bootstrap_comparison": "uplift minus risk-only",
        "customer_bootstrap_interval": "95% percentile interval with model refitting",
        "absolute_net_value_gate": "GO" if absolute_net_gate else "NO-GO",
        "no_action_baseline_value": 0.0,
        "uplift_decision_use": "GO" if primary and bootstrap_gate and absolute_net_gate else "NO-GO",
        "decision_reason": (
            "All relative and absolute net-value gates pass."
            if primary and bootstrap_gate and absolute_net_gate
            else "Relative superiority to risk-only is insufficient; the uplift policy must also have a positive lower 95% CI versus no action on validation and locked test."
        ),
        "rule": "lower 95% CI for uplift-minus-risk-only and lower 95% CI for absolute uplift-policy expected net value must both exceed zero on validation and locked test",
        "seeds": int(seeds),
        "bootstrap_replicates_per_split": int(bootstrap_replicates),
        "random_draws_per_seed_split": int(random_draws),
        "capacity_fraction_is_maximum_not_quota": True,
        "negative_expected_net_value_candidates_selected": False,
        "capacity_fraction": float(fraction),
        "baseline_target": float(baseline_target),
        "economics_are_synthetic": True,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    parser.add_argument("--random-draws", type=int, default=1000)
    parser.add_argument("--baseline-target", type=float, default=0.18)
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase3/v2/benchmark"))
    args = parser.parse_args()
    phase1 = {
        split: pd.read_csv(Path("data/splits") / f"{split}.csv")
        for split in ("train", "val", "test")
    }
    summary = run_benchmark(
        phase1, args.output, seeds=args.seeds,
        bootstrap_replicates=args.bootstrap_replicates,
        random_draws=args.random_draws, baseline_target=args.baseline_target,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

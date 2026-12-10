"""Exploratory Stage C operating-characteristic pilot (Telco-only).

This is a design pilot, not a confirmatory analysis and not a GO/NO-GO gate.
The independent outer unit is a resampled Phase 1 population context. Training
fractions, candidate models, and customer-level rows are nested within it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

from ecomopti.phase3.dgp_v2 import generate_v2_splits
from ecomopti.phase3.dgp_v4 import freeze_response_parameters

FAMILIES = (
    "null_effect",
    "constant",
    "risk_correlated",
    "risk_independent",
    "sparse_nonlinear",
    "mixed_beneficial_adverse",
    "heldout_mechanism_shift",
    "reference_v2",
    "reference_v4",
)
EFFECT_LEVELS = (-0.02, -0.01, -0.005, 0.0, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02)
FAMILY_EFFECT_LEVELS = {
    family: tuple(
        effect for effect in EFFECT_LEVELS
        if family != "sparse_nonlinear" or effect <= 0.01
    )
    for family in FAMILIES if family != "null_effect"
}
TRAIN_FRACTIONS = (0.50, 0.75, 1.00)
MODEL_KINDS = ("hgb_s", "interaction_logistic")
LCB_Z = 1.96  # Bonferroni simultaneous one-sided 95% lower bounds across 2 candidates
EXCLUDED = {
    "customerID", "E", "T", "Churn", "A", "Y", "true_propensity",
    "true_p0", "true_p1", "true_delta_p", "true_effect_y1_minus_y0",
    "synthetic_value_at_risk", "synthetic_treatment_cost",
    "true_incremental_net_value",
}
ECONOMICS = {"margin_rate": 0.30, "treatment_cost": 0.50, "horizon_months": 6}


def _resample_population(splits: dict[str, pd.DataFrame], seed: int, population_id: int):
    """Bootstrap each Telco Phase 1 split; IDs are synthetic row keys, not new people."""
    rng = np.random.default_rng(seed)
    sampled = {}
    for name in ("train", "val", "test"):
        source = splits[name]
        if source.empty:
            raise ValueError(f"{name} split is empty")
        idx = rng.integers(0, len(source), size=len(source))
        frame = source.iloc[idx].copy().reset_index(drop=True)
        frame["customerID"] = [f"pop{population_id}-{name}-{i}" for i in range(len(frame))]
        sampled[name] = frame
    return sampled


def _z(values: np.ndarray, mean: float | None = None, scale: float | None = None):
    values = np.asarray(values, dtype=float)
    mu = float(values.mean()) if mean is None else float(mean)
    sd = float(values.std()) if scale is None else float(scale)
    return (values - mu) / max(sd, 1e-8), mu, max(sd, 1e-8)


def _response_score(frame: pd.DataFrame, charge_mean: float, charge_scale: float,
                    tenure_mean: float, tenure_scale: float):
    charges = frame["MonthlyCharges"].to_numpy(dtype=float)
    tenure = frame["tenure"].to_numpy(dtype=float)
    monthly = frame.get("Contract_Month-to-month", pd.Series(np.zeros(len(frame)))).to_numpy(dtype=float)
    z_charge = (charges - charge_mean) / charge_scale
    z_tenure = (tenure - tenure_mean) / tenure_scale
    return z_tenure - 0.65 * z_charge + 0.45 * monthly + 0.30 * z_tenure * z_charge


def _family_effects(base: dict[str, pd.DataFrame], family: str, target_mean: float,
                    response_seed: int):
    """Return split-specific p0-p1 effects, with all thresholds fit on train only."""
    if family not in FAMILIES:
        raise ValueError(f"unknown DGP family: {family}")
    train = base["train"]
    p0_train = train["true_p0"].to_numpy(dtype=float)
    rng = np.random.default_rng(response_seed)
    heterogeneity = float(0.005 * rng.uniform(0.75, 1.25))

    charges = train["MonthlyCharges"].to_numpy(dtype=float)
    tenure = train["tenure"].to_numpy(dtype=float)
    monthly = train.get("Contract_Month-to-month", pd.Series(np.zeros(len(train)))).to_numpy(dtype=float)
    charge_mean, charge_scale = float(charges.mean()), max(float(charges.std()), 1.0)
    tenure_mean, tenure_scale = float(tenure.mean()), max(float(tenure.std()), 1.0)

    raw_train = _response_score(train, charge_mean, charge_scale, tenure_mean, tenure_scale)
    design_train = np.column_stack([np.ones(len(train)), p0_train])
    beta = np.linalg.lstsq(design_train, raw_train, rcond=None)[0]
    residual_train = raw_train - design_train @ beta
    residual_scale = max(float(residual_train.std()), 1e-8)
    risk_mean, risk_scale = float(p0_train.mean()), max(float(p0_train.std()), 1e-8)
    score_threshold = float(np.quantile(raw_train, 0.80))
    mixed_threshold = float(np.median(raw_train))

    params = {
        "family": family, "target_train_mean_signed_churn_reduction": float(target_mean),
        "heterogeneity_amplitude": heterogeneity, "response_seed": int(response_seed),
        "training_only_thresholds": {"sparse_q80": score_threshold, "mixed_median": mixed_threshold},
    }
    effects = {}
    v4_params = freeze_response_parameters(base, response_seed) if family == "reference_v4" else None
    ref_v4_train_mean = None

    for split_name in ("train", "val", "test"):
        frame = base[split_name]
        n = len(frame)
        if family == "null_effect":
            delta = np.zeros(n, dtype=float)
        elif family == "constant":
            delta = np.full(n, target_mean, dtype=float)
        elif family == "risk_correlated":
            risk_z = (frame["true_p0"].to_numpy(dtype=float) - risk_mean) / risk_scale
            delta = target_mean + heterogeneity * risk_z
        elif family in ("risk_independent", "heldout_mechanism_shift"):
            raw = _response_score(frame, charge_mean, charge_scale, tenure_mean, tenure_scale)
            p0 = frame["true_p0"].to_numpy(dtype=float)
            residual = raw - (beta[0] + beta[1] * p0)
            residual_z = residual / residual_scale
            delta = target_mean + heterogeneity * residual_z
            if family == "heldout_mechanism_shift" and split_name == "test":
                # Deliberate test-only response reversal; this is a transport stress case.
                delta = -delta
        elif family == "sparse_nonlinear":
            raw = _response_score(frame, charge_mean, charge_scale, tenure_mean, tenure_scale)
            active = raw >= score_threshold
            delta = np.zeros(n, dtype=float)
            delta[active] = target_mean / 0.20
        elif family == "mixed_beneficial_adverse":
            raw = _response_score(frame, charge_mean, charge_scale, tenure_mean, tenure_scale)
            delta = np.where(raw >= mixed_threshold,
                             target_mean + heterogeneity,
                             target_mean - heterogeneity)
        elif family == "reference_v2":
            shape = frame["true_delta_p"].to_numpy(dtype=float)
            reference_train = train["true_delta_p"].to_numpy(dtype=float)
            shape_mean, shape_scale = float(reference_train.mean()), max(float(reference_train.std()), 1e-8)
            delta = target_mean + heterogeneity * ((shape - shape_mean) / shape_scale)
        elif family == "reference_v4":
            params_v4 = v4_params
            charges_split = frame["MonthlyCharges"].to_numpy(dtype=float)
            tenure_split = frame["tenure"].to_numpy(dtype=float)
            monthly_split = frame.get("Contract_Month-to-month", pd.Series(np.zeros(len(frame)))).to_numpy(dtype=float)
            response_score_v4 = (
                params_v4.coefficients[0] * (tenure_split - params_v4.tenure_mean) / params_v4.tenure_scale
                + params_v4.coefficients[1] * (charges_split - params_v4.charge_mean) / params_v4.charge_scale
                + params_v4.coefficients[2] * monthly_split
            )
            shape = params_v4.amplitude * np.tanh(response_score_v4 - params_v4.threshold)
            if split_name == "train":
                ref_v4_train_mean = float(shape.mean())
            train_shape = params_v4.amplitude * np.tanh(
                params_v4.coefficients[0] * (tenure - params_v4.tenure_mean) / params_v4.tenure_scale
                + params_v4.coefficients[1] * (charges - params_v4.charge_mean) / params_v4.charge_scale
                + params_v4.coefficients[2] * monthly - params_v4.threshold
            )
            # Center/scale the reference response shape on training only, then
            # shift it to the pilot's target mean effect level.
            train_shape_sd = max(float(train_shape.std()), 1e-8)
            delta = target_mean + heterogeneity * ((shape - float(ref_v4_train_mean or 0.0)) / train_shape_sd)
        else:
            raise AssertionError(family)
        if not np.isfinite(delta).all():
            raise ValueError(f"{family}/{split_name}: non-finite treatment effects")
        effects[split_name] = np.asarray(delta, dtype=float)
    return effects, params


def _apply_effects(base: dict[str, pd.DataFrame], effects: dict[str, np.ndarray],
                   assignment_seed: int, outcome_seed: int):
    generated = {}
    for split_index, split_name in enumerate(("train", "val", "test")):
        frame = base[split_name].copy()
        p0 = frame["true_p0"].to_numpy(dtype=float)
        propensity = frame["true_propensity"].to_numpy(dtype=float)
        delta = np.asarray(effects[split_name], dtype=float)
        p1 = p0 - delta
        if (p1 < 0.0).any() or (p1 > 1.0).any() or not np.isfinite(p1).all():
            raise ValueError(f"{split_name}: potential outcome probability outside [0,1]")
        if (propensity <= 0.0).any() or (propensity >= 1.0).any():
            raise ValueError(f"{split_name}: propensity outside (0,1)")
        a_rng = np.random.default_rng(np.random.SeedSequence([assignment_seed, split_index, 5101]))
        y_rng = np.random.default_rng(np.random.SeedSequence([outcome_seed, split_index, 7103]))
        treatment = a_rng.binomial(1, propensity).astype(np.int8)
        observed_risk = np.where(treatment == 1, p1, p0)
        outcome = y_rng.binomial(1, observed_risk).astype(np.int8)
        value = frame["MonthlyCharges"].to_numpy(dtype=float) * ECONOMICS["horizon_months"] * ECONOMICS["margin_rate"]
        net = delta * value - ECONOMICS["treatment_cost"]
        frame["A"] = treatment
        frame["Y"] = outcome
        frame["true_p1"] = p1
        frame["true_delta_p"] = delta
        frame["true_effect_y1_minus_y0"] = -delta
        frame["synthetic_value_at_risk"] = value
        frame["synthetic_treatment_cost"] = ECONOMICS["treatment_cost"]
        frame["true_incremental_net_value"] = net
        generated[split_name] = frame
    return generated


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
        model = LogisticRegression(C=0.5, max_iter=2000, solver="lbfgs")
        model.fit(np.column_stack([x, a, x * a[:, None]]), y.astype(int))
        return model
    raise ValueError(kind)


def _predict_benefit(model, frame: pd.DataFrame, features: list[str], kind: str):
    x = frame[features].to_numpy(dtype=float)
    if kind == "hgb_s":
        mu1 = model.predict(np.column_stack([x, np.ones(len(x))]))
        mu0 = model.predict(np.column_stack([x, np.zeros(len(x))]))
    else:
        mu1 = model.predict_proba(np.column_stack([x, np.ones(len(x)), x]))[:, 1]
        mu0 = model.predict_proba(np.column_stack([x, np.zeros(len(x)), np.zeros_like(x)]))[:, 1]
    return np.asarray(mu0 - mu1, dtype=float)


def _select_positive(score: np.ndarray, fraction: float):
    score = np.asarray(score, dtype=float)
    selected = np.zeros(len(score), dtype=bool)
    cap = int(np.floor(len(score) * fraction))
    eligible = np.flatnonzero(score > 0.0)
    if cap and len(eligible):
        order = eligible[np.argsort(-score[eligible], kind="mergesort")]
        selected[order[:cap]] = True
    return selected


def _dr_net_contributions(frame: pd.DataFrame, mu0: np.ndarray, mu1: np.ndarray):
    """AIPW incremental-net-benefit contributions; propensity is known by design."""
    a = frame["A"].to_numpy(dtype=float)
    y = frame["Y"].to_numpy(dtype=float)
    e = frame["true_propensity"].to_numpy(dtype=float)
    if (e <= 0.0).any() or (e >= 1.0).any():
        raise ValueError("propensity must lie strictly inside (0,1)")
    benefit_dr = (
        mu0 - mu1
        + (1.0 - a) / (1.0 - e) * (y - mu0)
        - a / e * (y - mu1)
    )
    value = frame["synthetic_value_at_risk"].to_numpy(dtype=float)
    cost = frame["synthetic_treatment_cost"].to_numpy(dtype=float)
    return benefit_dr * value - cost


def _selected_effect_shares(true_delta: np.ndarray, selected: np.ndarray):
    """Separate strictly adverse effects from zero/no-benefit selections."""
    if not selected.any():
        return {"adverse_share": 0.0, "nonbenefit_share": 0.0, "zero_effect_share": 0.0}
    chosen = np.asarray(true_delta, dtype=float)[selected]
    return {
        "adverse_share": float(np.mean(chosen < -1e-12)),
        "nonbenefit_share": float(np.mean(chosen <= 1e-12)),
        "zero_effect_share": float(np.mean(np.abs(chosen) <= 1e-12)),
    }


def _evaluate_context(generated: dict[str, pd.DataFrame], train_fraction: float,
                      training_seed: int, capacity_fraction: float = 0.20):
    train_full, val, test = generated["train"], generated["val"], generated["test"]
    n_train = max(100, int(np.floor(len(train_full) * train_fraction)))
    rng = np.random.default_rng(training_seed)
    indices = rng.choice(len(train_full), size=n_train, replace=False)
    train = train_full.iloc[indices].reset_index(drop=True)
    features = [c for c in train.columns if c not in EXCLUDED]
    if not features:
        raise ValueError("no model features remain")
    models = {kind: _fit_model(train, features, training_seed + i, kind)
              for i, kind in enumerate(MODEL_KINDS)}

    val_dr, val_dr_se, val_dr_lcb = {}, {}, {}
    for kind in MODEL_KINDS:
        x_val = val[features].to_numpy(dtype=float)
        if kind == "hgb_s":
            mu0 = np.clip(models[kind].predict(np.column_stack([x_val, np.zeros(len(val))])), 0, 1)
            mu1 = np.clip(models[kind].predict(np.column_stack([x_val, np.ones(len(val))])), 0, 1)
        else:
            mu0 = models[kind].predict_proba(
                np.column_stack([x_val, np.zeros(len(val)), np.zeros_like(x_val)])
            )[:, 1]
            mu1 = models[kind].predict_proba(
                np.column_stack([x_val, np.ones(len(val)), x_val])
            )[:, 1]
        benefit = mu0 - mu1
        score = benefit * val["synthetic_value_at_risk"].to_numpy(dtype=float) - val["synthetic_treatment_cost"].to_numpy(dtype=float)
        candidate_policy = _select_positive(score, capacity_fraction)
        contributions = _dr_net_contributions(val, mu0, mu1)
        influence = np.where(candidate_policy, contributions, 0.0)
        val_dr[kind] = float(influence.sum())
        val_dr_se[kind] = (
            float(np.std(influence, ddof=1) * np.sqrt(len(influence)))
            if len(influence) > 1 else 0.0
        )
        # 1.96 is the Bonferroni critical value: one-sided alpha=.025 per
        # pre-specified candidate, controlling family-wise alpha=.05 across 2.
        val_dr_lcb[kind] = float(val_dr[kind] - LCB_Z * val_dr_se[kind])

    selected_kind = max(MODEL_KINDS, key=lambda kind: val_dr[kind])
    selected_model = selected_kind if val_dr[selected_kind] > 0.0 else "no_action"
    selected_kind_lcb = max(MODEL_KINDS, key=lambda kind: val_dr_lcb[kind])
    selected_model_lcb = (
        selected_kind_lcb if val_dr_lcb[selected_kind_lcb] > 0.0 else "no_action"
    )

    diagnostic_kind = selected_kind
    test_benefit = _predict_benefit(models[diagnostic_kind], test, features, diagnostic_kind)
    test_score = (
        test_benefit * test["synthetic_value_at_risk"].to_numpy(dtype=float)
        - test["synthetic_treatment_cost"].to_numpy(dtype=float)
    )
    uplift_selected = (
        _select_positive(test_score, capacity_fraction)
        if selected_model != "no_action" else np.zeros(len(test), dtype=bool)
    )

    diagnostic_kind_lcb = selected_kind_lcb
    test_benefit_lcb = _predict_benefit(
        models[diagnostic_kind_lcb], test, features, diagnostic_kind_lcb
    )
    test_score_lcb = (
        test_benefit_lcb * test["synthetic_value_at_risk"].to_numpy(dtype=float)
        - test["synthetic_treatment_cost"].to_numpy(dtype=float)
    )
    uplift_selected_lcb = (
        _select_positive(test_score_lcb, capacity_fraction)
        if selected_model_lcb != "no_action" else np.zeros(len(test), dtype=bool)
    )

    controls = train.loc[train["A"] == 0]
    if controls["Y"].nunique() != 2:
        raise ValueError("risk model controls must contain both outcome classes")
    risk_model = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs")
    risk_model.fit(controls[features].to_numpy(dtype=float), controls["Y"].to_numpy(dtype=int))
    risk = risk_model.predict_proba(test[features].to_numpy(dtype=float))[:, 1]
    value = test["synthetic_value_at_risk"].to_numpy(dtype=float)
    risk_score = risk * value
    risk_selected = np.zeros(len(test), dtype=bool)
    cap = int(np.floor(len(test) * capacity_fraction))
    if cap:
        risk_selected[np.argsort(-risk_score, kind="mergesort")[:cap]] = True

    truth = test["true_incremental_net_value"].to_numpy(dtype=float)
    oracle_selected = _select_positive(truth, capacity_fraction)
    random_value = (cap / len(test)) * float(truth.sum()) if len(test) else 0.0
    uplift_value = float(truth[uplift_selected].sum())
    uplift_value_lcb = float(truth[uplift_selected_lcb].sum())
    risk_value = float(truth[risk_selected].sum())
    oracle_value = float(truth[oracle_selected].sum())
    true_delta = test["true_delta_p"].to_numpy(dtype=float)
    cate_bias = float(np.mean(test_benefit - true_delta))
    cate_rmse = float(np.sqrt(np.mean((test_benefit - true_delta) ** 2)))
    baseline_shares = _selected_effect_shares(true_delta, uplift_selected)
    lcb_shares = _selected_effect_shares(true_delta, uplift_selected_lcb)
    treatment_cost = test["synthetic_treatment_cost"].to_numpy(dtype=float)
    gross_benefit = true_delta * value
    selected_gross_benefit = float(gross_benefit[uplift_selected].sum())
    selected_gross_benefit_lcb = float(gross_benefit[uplift_selected_lcb].sum())
    selected_cost = float(treatment_cost[uplift_selected].sum())
    selected_cost_lcb = float(treatment_cost[uplift_selected_lcb].sum())
    selected_mean_effect = (
        float(true_delta[uplift_selected].mean() * 100) if uplift_selected.any() else 0.0
    )
    selected_mean_effect_lcb = (
        float(true_delta[uplift_selected_lcb].mean() * 100) if uplift_selected_lcb.any() else 0.0
    )
    selected_validation_value = (
        val_dr[selected_kind] if selected_model != "no_action" else 0.0
    )
    best_candidate = max(val_dr.values())
    best_candidate_lcb = max(val_dr_lcb.values())
    second_candidate = min(val_dr.values())
    return {
        "training_fraction": float(train_fraction), "training_n": int(n_train),
        "selected_model": selected_model, "selected_model_lcb": selected_model_lcb,
        "intervention_selected": bool(selected_model != "no_action"),
        "intervention_selected_lcb": bool(selected_model_lcb != "no_action"),
        "validation_dr_value_per_1000": float(selected_validation_value / len(val) * 1000),
        "validation_best_candidate_dr_per_1000": float(best_candidate / len(val) * 1000),
        "validation_best_candidate_lcb_per_1000": float(best_candidate_lcb / len(val) * 1000),
        "validation_best_candidate_se_per_1000": float(
            val_dr_se[selected_kind] / len(val) * 1000
        ),
        "validation_hgb_dr_per_1000": float(val_dr["hgb_s"] / len(val) * 1000),
        "validation_interaction_logistic_dr_per_1000": float(
            val_dr["interaction_logistic"] / len(val) * 1000
        ),
        "validation_candidate_gap_per_1000": float(
            (best_candidate - second_candidate) / len(val) * 1000
        ),
        "test_policy_value_per_1000": float(uplift_value / len(test) * 1000),
        "test_policy_value_lcb_per_1000": float(uplift_value_lcb / len(test) * 1000),
        "test_advantage_vs_risk_lcb_per_1000": float((uplift_value_lcb - risk_value) / len(test) * 1000),
        "test_risk_value_per_1000": float(risk_value / len(test) * 1000),
        "test_random_value_per_1000": float(random_value / len(test) * 1000),
        "test_oracle_value_per_1000": float(oracle_value / len(test) * 1000),
        "test_advantage_vs_risk_per_1000": float((uplift_value - risk_value) / len(test) * 1000),
        "test_regret_per_1000": float((oracle_value - uplift_value) / len(test) * 1000),
        "test_regret_lcb_per_1000": float((oracle_value - uplift_value_lcb) / len(test) * 1000),
        "test_selected_n": int(uplift_selected.sum()),
        "test_selected_fraction": float(uplift_selected.mean()),
        "test_selected_n_lcb": int(uplift_selected_lcb.sum()),
        "test_selected_fraction_lcb": float(uplift_selected_lcb.mean()),
        "test_selected_adverse_share": baseline_shares["adverse_share"],
        "test_selected_nonbenefit_share": baseline_shares["nonbenefit_share"],
        "test_selected_zero_effect_share": baseline_shares["zero_effect_share"],
        "test_selected_adverse_share_lcb": lcb_shares["adverse_share"],
        "test_selected_nonbenefit_share_lcb": lcb_shares["nonbenefit_share"],
        "test_selected_zero_effect_share_lcb": lcb_shares["zero_effect_share"],
        "test_selected_mean_effect_pp": selected_mean_effect,
        "test_selected_mean_effect_pp_lcb": selected_mean_effect_lcb,
        "test_selected_gross_benefit_per_1000": float(selected_gross_benefit / len(test) * 1000),
        "test_selected_gross_benefit_lcb_per_1000": float(selected_gross_benefit_lcb / len(test) * 1000),
        "test_selected_cost_per_1000": float(selected_cost / len(test) * 1000),
        "test_selected_cost_lcb_per_1000": float(selected_cost_lcb / len(test) * 1000),
        "test_true_mean_effect_pp": float(true_delta.mean() * 100),
        "test_cate_bias_pp": float(cate_bias * 100),
        "test_cate_rmse_pp": float(cate_rmse * 100),
        "test_mean_true_net_value_per_customer": float(truth.mean()),
    }


def run_pilot(phase1_splits: dict[str, pd.DataFrame], output_dir: str | Path,
              *, population_draws: int = 2, capacity_fraction: float = 0.20,
              seed: int = 20261210):
    if population_draws < 2:
        raise ValueError("pilot requires at least two population draws")
    if set(phase1_splits) != {"train", "val", "test"}:
        raise ValueError("Phase 1 splits must contain train, val, and test")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, failures, manifests = [], [], []
    for pop_id in range(population_draws):
        population_seed = seed + 1000 + pop_id
        sampled = _resample_population(phase1_splits, population_seed, pop_id)
        baseline_dir = out / f"population_{pop_id}" / "baseline"
        base = generate_v2_splits(sampled, baseline_dir, seed=seed + 2000 + pop_id,
                                  baseline_target=0.18, assignment_rate=0.35,
                                  harmful_fraction=0.35)["splits"]
        source_digest = hashlib.sha256()
        for split_name in ("train", "val", "test"):
            source_digest.update(sampled[split_name].to_csv(index=False).encode("utf-8"))
        manifests.append({
            "population_id": pop_id, "population_seed": population_seed,
            "baseline_seed": seed + 2000 + pop_id,
            "source_sample_sha256": source_digest.hexdigest(),
            "split_sizes": {k: len(v) for k, v in sampled.items()},
            "baseline_risk_model": "v2 train-only OOF-calibrated logistic",
            "assignment_mechanism": "v2 covariate-dependent Bernoulli propensity",
        })
        for family_index, family in enumerate(FAMILIES):
            effect_grid = (0.0,) if family == "null_effect" else FAMILY_EFFECT_LEVELS[family];
            for effect_index, effect in enumerate(effect_grid):
                response_seed = seed + 100000 + pop_id * 10000 + family_index * 100 + effect_index
                assignment_seed = seed + 200000 + pop_id * 10000 + family_index * 100 + effect_index
                outcome_seed = seed + 300000 + pop_id * 10000 + family_index * 100 + effect_index
                context_id = f"pop{pop_id}-{family}-effect{effect:+.4f}"
                try:
                    effects, params = _family_effects(base, family, effect, response_seed)
                    generated = _apply_effects(base, effects, assignment_seed, outcome_seed)
                    for fraction_index, fraction in enumerate(TRAIN_FRACTIONS):
                        training_seed = seed + 400000 + pop_id * 100000 + family_index * 1000 + effect_index * 100 + fraction_index
                        result = _evaluate_context(generated, fraction, training_seed, capacity_fraction)
                        rows.append({
                            "context_id": context_id, "population_id": pop_id,
                            "family": family, "target_train_effect_pp": effect * 100,
                            "training_fraction": fraction, "response_seed": response_seed,
                            "assignment_seed": assignment_seed, "outcome_seed": outcome_seed,
                            "training_seed": training_seed,
                            "assignment_mode": "covariate_dependent_bernoulli_v2",
                            "economic_scenario": "synthetic_low_cost_sensitivity_only",
                            "response_parameters_json": json.dumps(params, sort_keys=True),
                            "validation_test_optimism_gap_per_1000": (
                                result["validation_dr_value_per_1000"] - result["test_policy_value_per_1000"]
                            ),
                            **result,
                        })
                except Exception as exc:
                    failures.append({
                        "context_id": context_id, "population_id": pop_id,
                        "family": family, "target_train_effect_pp": effect * 100,
                        "error_type": type(exc).__name__, "error": str(exc),
                    })
    metrics = pd.DataFrame(rows)
    failure_df = pd.DataFrame(failures, columns=["context_id", "population_id", "family", "target_train_effect_pp", "error_type", "error"])
    metrics.to_csv(out / "context_metrics.csv", index=False)
    failure_df.to_csv(out / "failure_log.csv", index=False)
    if not metrics.empty:
        group_cols = ["family", "target_train_effect_pp", "training_fraction"]
        summary = metrics.groupby(group_cols, dropna=False).agg(
            n_contexts=("context_id", "nunique"),
            intervention_rate=("intervention_selected", "mean"),
            intervention_rate_lcb=("intervention_selected_lcb", "mean"),
            mean_policy_value_per_1000=("test_policy_value_per_1000", "mean"),
            sd_policy_value_per_1000=("test_policy_value_per_1000", "std"),
            mean_policy_value_lcb_per_1000=("test_policy_value_lcb_per_1000", "mean"),
            sd_policy_value_lcb_per_1000=("test_policy_value_lcb_per_1000", "std"),
            mean_advantage_vs_risk_per_1000=("test_advantage_vs_risk_per_1000", "mean"),
            sd_advantage_vs_risk_per_1000=("test_advantage_vs_risk_per_1000", "std"),
            mean_advantage_vs_risk_lcb_per_1000=("test_advantage_vs_risk_lcb_per_1000", "mean"),
            sd_advantage_vs_risk_lcb_per_1000=("test_advantage_vs_risk_lcb_per_1000", "std"),
            mean_regret_per_1000=("test_regret_per_1000", "mean"),
            sd_regret_per_1000=("test_regret_per_1000", "std"),
            mean_regret_lcb_per_1000=("test_regret_lcb_per_1000", "mean"),
            sd_regret_lcb_per_1000=("test_regret_lcb_per_1000", "std"),
            mean_cate_bias_pp=("test_cate_bias_pp", "mean"),
            sd_cate_bias_pp=("test_cate_bias_pp", "std"),
            mean_cate_rmse_pp=("test_cate_rmse_pp", "mean"),
            sd_cate_rmse_pp=("test_cate_rmse_pp", "std"),
            mean_adverse_share=("test_selected_adverse_share", "mean"),
            sd_adverse_share=("test_selected_adverse_share", "std"),
            mean_nonbenefit_share=("test_selected_nonbenefit_share", "mean"),
            sd_nonbenefit_share=("test_selected_nonbenefit_share", "std"),
            mean_zero_effect_share=("test_selected_zero_effect_share", "mean"),
            sd_zero_effect_share=("test_selected_zero_effect_share", "std"),
            mean_selected_effect_pp=("test_selected_mean_effect_pp", "mean"),
            sd_selected_effect_pp=("test_selected_mean_effect_pp", "std"),
            mean_selected_effect_lcb_pp=("test_selected_mean_effect_pp_lcb", "mean"),
            sd_selected_effect_lcb_pp=("test_selected_mean_effect_pp_lcb", "std"),
            mean_selected_gross_benefit_per_1000=("test_selected_gross_benefit_per_1000", "mean"),
            sd_selected_gross_benefit_per_1000=("test_selected_gross_benefit_per_1000", "std"),
            mean_selected_gross_benefit_lcb_per_1000=("test_selected_gross_benefit_lcb_per_1000", "mean"),
            sd_selected_gross_benefit_lcb_per_1000=("test_selected_gross_benefit_lcb_per_1000", "std"),
            mean_selected_cost_per_1000=("test_selected_cost_per_1000", "mean"),
            sd_selected_cost_per_1000=("test_selected_cost_per_1000", "std"),
            mean_selected_cost_lcb_per_1000=("test_selected_cost_lcb_per_1000", "mean"),
            sd_selected_cost_lcb_per_1000=("test_selected_cost_lcb_per_1000", "std"),
            mean_validation_dr_value_per_1000=("validation_dr_value_per_1000", "mean"),
            mean_validation_best_candidate_dr_per_1000=("validation_best_candidate_dr_per_1000", "mean"),
            mean_validation_best_candidate_lcb_per_1000=("validation_best_candidate_lcb_per_1000", "mean"),
            mean_validation_test_optimism_gap_per_1000=("validation_test_optimism_gap_per_1000", "mean"),
            sd_validation_test_optimism_gap_per_1000=("validation_test_optimism_gap_per_1000", "std"),
        ).reset_index()
        n = summary["n_contexts"].clip(lower=1)
        summary["mcse_intervention_rate"] = np.sqrt(
            summary["intervention_rate"] * (1.0 - summary["intervention_rate"]) / n
        )
        summary["mcse_intervention_rate_lcb"] = np.sqrt(
            summary["intervention_rate_lcb"] * (1.0 - summary["intervention_rate_lcb"]) / n
        )
        for mean_col, sd_col in (
            ("mean_policy_value_per_1000", "sd_policy_value_per_1000"),
            ("mean_policy_value_lcb_per_1000", "sd_policy_value_lcb_per_1000"),
            ("mean_advantage_vs_risk_per_1000", "sd_advantage_vs_risk_per_1000"),
            ("mean_advantage_vs_risk_lcb_per_1000", "sd_advantage_vs_risk_lcb_per_1000"),
            ("mean_regret_per_1000", "sd_regret_per_1000"),
            ("mean_regret_lcb_per_1000", "sd_regret_lcb_per_1000"),
            ("mean_cate_bias_pp", "sd_cate_bias_pp"),
            ("mean_cate_rmse_pp", "sd_cate_rmse_pp"),
            ("mean_adverse_share", "sd_adverse_share"),
            ("mean_nonbenefit_share", "sd_nonbenefit_share"),
            ("mean_zero_effect_share", "sd_zero_effect_share"),
            ("mean_selected_effect_pp", "sd_selected_effect_pp"),
            ("mean_selected_effect_lcb_pp", "sd_selected_effect_lcb_pp"),
            ("mean_selected_gross_benefit_per_1000", "sd_selected_gross_benefit_per_1000"),
            ("mean_selected_gross_benefit_lcb_per_1000", "sd_selected_gross_benefit_lcb_per_1000"),
            ("mean_selected_cost_per_1000", "sd_selected_cost_per_1000"),
            ("mean_selected_cost_lcb_per_1000", "sd_selected_cost_lcb_per_1000"),
            ("mean_validation_test_optimism_gap_per_1000", "sd_validation_test_optimism_gap_per_1000"),
        ):
            summary[f"mcse_{mean_col}"] = summary[sd_col] / np.sqrt(n)
        summary.to_csv(out / "pilot_summary.csv", index=False)
    else:
        summary = pd.DataFrame()
    manifest = {
        "protocol": "stage_c_oc_pilot_v0.3_exploratory",
        "seed": seed, "population_draws": population_draws,
        "families": list(FAMILIES), "effect_levels_probability": list(EFFECT_LEVELS),
        "effect_levels_percentage_points": [x * 100 for x in EFFECT_LEVELS],
        "effect_levels_by_family_percentage_points": {
            family: [x * 100 for x in levels]
            for family, levels in FAMILY_EFFECT_LEVELS.items()
        },
        "training_fractions": list(TRAIN_FRACTIONS), "capacity_fraction_max": capacity_fraction,
        "economics": ECONOMICS,
        "independent_unit": "resampled Phase 1 population context; all rows/models/training fractions nested",
        "population_scope": "bootstrap resampling of the observed Telco Phase 1 splits; not external-population representativeness",
        "selection": "two S-Learner candidates selected by validation DR value; no-action allowed; locked test only for selected policy",
        "selection_sensitivity": "Bonferroni simultaneous one-sided 95% lower bounds across the 2 pre-specified S-Learner candidates (z=1.96); exploratory sensitivity only, not a frozen acceptance gate and not adjusted across separate DGP families/effect levels/training-fraction analyses",
        "comparators": ["no_action", "deployable_control_trained_risk_priority", "expected_random_fixed_capacity", "simulator_truth_oracle"],
        "not_estimated": [
            "formal type-I error and power with adequate independent context count",
            "confirmatory confidence-interval coverage",
            "decision-equivalence under a user-approved value tolerance",
            "real-world revenue, margin, ROI, or campaign impact",
        ],
        "failure_count": len(failures), "successful_context_fraction_records": len(rows),
        "population_contexts": manifests,
        "verdict": "EXPLORATORY_ONLY_NO_FORMAL_GO_GATE",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"manifest": manifest, "metrics": metrics, "summary": summary, "failures": failure_df}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--population-draws", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--capacity-fraction", type=float, default=0.20)
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase3/oc_pilot"))
    args = parser.parse_args()
    splits = {name: pd.read_csv(Path("data/splits") / f"{name}.csv")
              for name in ("train", "val", "test")}
    result = run_pilot(splits, args.output, population_draws=args.population_draws,
                       capacity_fraction=args.capacity_fraction, seed=args.seed)
    print(json.dumps(result["manifest"], indent=2))


if __name__ == "__main__":
    main()

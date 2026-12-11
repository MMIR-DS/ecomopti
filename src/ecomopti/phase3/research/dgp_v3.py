"""DGP v3: separate assignment randomness, DGP-parameter uncertainty, and economics."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .dgp_v2 import generate_v2_splits


ECONOMIC_SCENARIOS = {
    "reference_infeasible": {"contribution_margin_rate": 0.30, "treatment_cost": 10.00},
    "low_cost_sensitivity": {"contribution_margin_rate": 0.30, "treatment_cost": 0.50},
    "higher_margin_sensitivity": {"contribution_margin_rate": 0.50, "treatment_cost": 0.50},
}


def generate_v3_splits(
    splits: dict[str, pd.DataFrame],
    output_dir: Path | str,
    *,
    random_seed: int,
    dgp_seed: int,
    economic_scenario: str = "reference_infeasible",
    baseline_target: float = 0.18,
    assignment_rate: float = 0.35,
    harmful_fraction: float = 0.35,
) -> dict:
    """Generate data with independently seeded treatment/outcome and DGP truth.

    dgp_seed changes the response-function coefficients and effect amplitude.
    random_seed changes Bernoulli treatment assignment and observed outcomes.
    The Phase 1 covariate rows remain fixed, so DGP-seed intervals quantify
    parameter-function variation conditional on this source covariate sample.
    """
    if economic_scenario not in ECONOMIC_SCENARIOS:
        raise ValueError(f"unknown economic_scenario: {economic_scenario}")
    if not 0.05 < harmful_fraction < 0.95:
        raise ValueError("harmful_fraction must be in (0.05, 0.95)")
    if random_seed < 0 or dgp_seed < 0:
        raise ValueError("seeds must be non-negative")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    # Keep v2 intermediate artifacts and manifest isolated from the v3 outputs.
    base_output = output / "_base_dgp_v2"
    base = generate_v2_splits(
        splits, base_output, seed=random_seed, baseline_target=baseline_target,
        assignment_rate=assignment_rate, harmful_fraction=harmful_fraction,
    )
    frames = base["splits"]
    rng = np.random.default_rng(dgp_seed)
    coefficients = np.array([0.55, 0.35, 0.20]) + rng.normal(
        loc=0.0, scale=[0.06, 0.06, 0.025], size=3
    )
    amplitude = float(0.035 * rng.uniform(0.85, 1.15))

    train = frames["train"]
    train_charges = train["MonthlyCharges"].to_numpy(dtype=float)
    train_tenure = train["tenure"].to_numpy(dtype=float)
    charge_scale = max(float(splits["train"]["MonthlyCharges"].std()), 1.0)
    tenure_scale = max(float(splits["train"]["tenure"].std()), 1.0)
    charge_mean = float(splits["train"]["MonthlyCharges"].mean())
    tenure_mean = float(splits["train"]["tenure"].mean())
    train_monthly = train.get("Contract_Month-to-month", pd.Series(np.zeros(len(train)))).to_numpy(dtype=float)
    train_score = (
        coefficients[0] * (train_tenure - tenure_mean) / tenure_scale
        + coefficients[1] * (train_charges - charge_mean) / charge_scale
        + coefficients[2] * train_monthly
    )
    threshold = float(np.quantile(train_score, harmful_fraction))
    economics = ECONOMIC_SCENARIOS[economic_scenario]
    split_names = ("train", "val", "test")

    for split_index, split_name in enumerate(split_names):
        frame = frames[split_name].copy()
        source = splits[split_name]
        charges = source["MonthlyCharges"].to_numpy(dtype=float)
        tenure = source["tenure"].to_numpy(dtype=float)
        monthly = source.get("Contract_Month-to-month", pd.Series(np.zeros(len(source)))).to_numpy(dtype=float)
        z_charge = (charges - charge_mean) / charge_scale
        z_tenure = (tenure - tenure_mean) / tenure_scale
        response_score = coefficients[0] * z_tenure + coefficients[1] * z_charge + coefficients[2] * monthly
        delta_p = amplitude * np.tanh(response_score - threshold)
        p0 = frame["true_p0"].to_numpy(dtype=float)
        p1 = p0 - delta_p
        if not np.isfinite(p1).all() or (p1 < 0).any() or (p1 > 1).any():
            raise ValueError(f"{split_name}: invalid potential-outcome probabilities")

        propensity = frame["true_propensity"].to_numpy(dtype=float)
        streams = np.random.SeedSequence([random_seed, split_index, 7103]).spawn(2)
        assignment_rng, outcome_rng = (np.random.default_rng(stream) for stream in streams)
        treatment = assignment_rng.binomial(1, propensity).astype(np.int8)
        observed_risk = np.where(treatment == 1, p1, p0)
        outcome = outcome_rng.binomial(1, observed_risk).astype(np.int8)

        value_at_risk = charges * 6.0 * economics["contribution_margin_rate"]
        net_value = delta_p * value_at_risk - economics["treatment_cost"]
        frame["A"] = treatment
        frame["Y"] = outcome
        frame["true_p1"] = p1
        frame["true_delta_p"] = delta_p
        frame["true_effect_y1_minus_y0"] = p1 - p0
        frame["synthetic_value_at_risk"] = value_at_risk
        frame["synthetic_treatment_cost"] = economics["treatment_cost"]
        frame["true_incremental_net_value"] = net_value
        frame.to_csv(output / f"{split_name}_uplift.csv", index=False)
        frames[split_name] = frame

    manifest = {
        "dgp_version": "3.0",
        "random_seed": int(random_seed),
        "dgp_seed": int(dgp_seed),
        "covariate_population_scope": "fixed Phase 1 split rows; no claim of new-source-population generalization",
        "parameter_variation": {
            "response_coefficients_z_tenure_z_charges_monthly_contract": coefficients.tolist(),
            "effect_amplitude": amplitude,
            "harmful_fraction_train_threshold": float(harmful_fraction),
            "response_threshold": threshold,
        },
        "assignment": "Bernoulli(true_propensity), with independent random stream",
        "outcome": "Bernoulli(true_p1 if A=1 else true_p0), with independent random stream",
        "estimand": "absolute six-month churn probability reduction p0 - p1",
        "economics": {
            "scenario": economic_scenario,
            **economics,
            "value_at_risk_formula": "MonthlyCharges * 6 * contribution_margin_rate",
            "net_value_formula": "true_delta_p * value_at_risk - treatment_cost",
            "unit": "synthetic_value_unit",
        },
        "source_dgp_v2_manifest": base["manifest"],
    }
    manifest["output_files_sha256"] = {
        f"{split_name}_uplift.csv": hashlib.sha256(
            (output / f"{split_name}_uplift.csv").read_bytes()
        ).hexdigest()
        for split_name in split_names
    }
    manifest["top_level_manifest"] = "manifest.json"
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"splits": frames, "manifest": manifest}

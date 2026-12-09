"""Reproducible randomized semi-synthetic DGP. Y=1 means churn; A=1 means treatment."""
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from ecomopti.phase3.config import DGP_VERSION, META_COLUMNS, PROCESSED_DIR, RANDOM_STATE, SPLITS, PROPENSITY_BOUNDS

logger = logging.getLogger(__name__)
SEED_OFFSETS = {"train": 0, "val": 1, "test": 2}

def _sigmoid(x):
    x = np.asarray(x, dtype=float)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

def build_dgp_components(frame, response_scenario="beneficial"):
    if response_scenario not in ("beneficial", "mixed"):
        raise ValueError("Unknown response scenario: {}".format(response_scenario))
    required = {"tenure", "MonthlyCharges"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError("Missing DGP inputs: {}".format(missing))
    tenure = pd.to_numeric(frame["tenure"], errors="raise").to_numpy(float)
    charges = pd.to_numeric(frame["MonthlyCharges"], errors="raise").to_numpy(float)
    if not (np.isfinite(tenure).all() and np.isfinite(charges).all()) or (tenure < 0).any():
        raise ValueError("DGP covariates must be finite and tenure non-negative.")
    monthly = pd.to_numeric(frame.get("Contract_Month-to-month", pd.Series(0, index=frame.index)), errors="coerce").fillna(0).to_numpy(float)
    security = pd.to_numeric(frame.get("OnlineSecurity_No", pd.Series(0, index=frame.index)), errors="coerce").fillna(0).to_numpy(float)
    usage = np.clip(0.30 * tenure / 60 + 0.40 * security + 0.30 * (1 - monthly), 0, 1)
    elasticity = np.where(charges < 50, 1.5, np.where(charges > 80, 0.3, 1.0))
    competition = np.clip(0.30 + 0.35 * _sigmoid((charges - 65) / 18) + 0.15 * _sigmoid((24 - tenure) / 12), 0.30, 0.90)
    new = (tenure < 12).astype(float)
    logits = (-0.60 + 0.45 * usage + 0.30 * new - 0.50 * competition
              - 0.25 * elasticity + 0.20 * np.log1p(tenure)
              + 0.40 * usage * (1 - monthly) - 0.30 * elasticity * competition)
    propensity = 0.20 + 0.60 * _sigmoid(logits)
    def binary_feature(name):
        return pd.to_numeric(frame.get(name, pd.Series(0, index=frame.index)),
                             errors="coerce").fillna(0).to_numpy(float)

    # Baseline risk and treatment response deliberately use different
    # pre-treatment feature families. This prevents a risk-only ranker from
    # being the oracle policy by construction.
    senior = binary_feature("SeniorCitizen")
    partner = binary_feature("Partner_Yes")
    dependents = binary_feature("Dependents_Yes")
    support_gap = binary_feature("TechSupport_No")
    fiber = binary_feature("InternetService_Fiber optic")
    paperless = binary_feature("PaperlessBilling_Yes")

    p0 = np.clip(
        0.08 + 0.07 * new + 0.08 * monthly + 0.04 * senior
        + 0.035 * (charges > 80).astype(float)
        + 0.015 * (charges < 35).astype(float) - 0.025 * partner,
        0.04, 0.40,
    )
    reduction = np.clip(
        0.06 + 0.16 * security + 0.14 * support_gap + 0.10 * fiber
        + 0.08 * paperless + 0.05 * usage - 0.06 * dependents
        + 0.04 * (1.0 - competition),
        0.05, 0.55,
    )
    if response_scenario == "mixed":
        # Deliberately heterogeneous stress scenario: a known beneficial
        # subgroup, a null subgroup, and a harmful subgroup. These masks use
        # only pre-treatment covariates and are visible to the CATE learner.
        beneficial = (security == 0) & (monthly == 0)
        harmful = (security == 1) & (monthly == 1)
        reduction = np.where(beneficial, 0.30, np.where(harmful, -0.20, 0.0))
    p1 = p0 * (1 - reduction)
    return {
        "context": pd.DataFrame({"usage_intensity": usage, "price_elasticity": elasticity,
                                 "market_competition": competition, "is_monthly_contract": monthly.astype(int)},
                                index=frame.index),
        "true_propensity": propensity, "p0_churn": p0, "p1_churn": p1,
        "tau_cate_churn": p1 - p0, "absolute_churn_reduction": p0 - p1,
    }

def generate_split(frame, split, seed, response_scenario="beneficial"):
    if split not in SPLITS:
        raise ValueError("Unknown split: {}".format(split))
    if "customerID" not in frame or frame["customerID"].duplicated().any():
        raise ValueError("customerID must exist and be unique within each split.")
    dgp = build_dgp_components(frame, response_scenario=response_scenario)
    rng = np.random.default_rng(int(seed))
    A = rng.binomial(1, dgp["true_propensity"]).astype(int)
    risk = np.where(A == 1, dgp["p1_churn"], dgp["p0_churn"])
    result = frame.drop(columns=["E", "T"], errors="ignore").copy()
    for col in dgp["context"]:
        result[col] = dgp["context"][col]
    result["A"], result["Y"] = A, rng.binomial(1, risk).astype(int)
    for col in ("true_propensity", "p0_churn", "p1_churn", "tau_cate_churn", "absolute_churn_reduction"):
        result[col] = dgp[col]
    result["dgp_version"], result["dgp_seed"], result["split_name"] = DGP_VERSION, int(seed), split
    return result

def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    contract_features, seeds = None, {}
    for split in SPLITS:
        path = Path("data/splits") / (split + ".csv")
        if not path.exists():
            raise FileNotFoundError("Run Phase 1 first; missing {}".format(path))
        seed = RANDOM_STATE + SEED_OFFSETS[split]
        frame = generate_split(pd.read_csv(path), split, seed)
        frame.to_csv(PROCESSED_DIR / (split + "_uplift.csv"), index=False)
        features = [c for c in frame.columns if c not in META_COLUMNS]
        if contract_features is None:
            contract_features = features
        elif features != contract_features:
            raise ValueError("Feature order/schema differs in split {}".format(split))
        seeds[split] = seed
        logger.info("%s n=%d treated=%.3f e=[%.3f,%.3f] mean_tau=%.5f",
                    split, len(frame), frame.A.mean(), frame.true_propensity.min(),
                    frame.true_propensity.max(), frame.tau_cate_churn.mean())
    contract = {"dgp_version": DGP_VERSION, "features": contract_features,
                "metadata_columns": sorted(META_COLUMNS), "split_seeds": seeds,
                "propensity_bounds": list(PROPENSITY_BOUNDS),
                "semantics": {"Y": "1=churn", "A": "1=treatment",
                              "tau_cate_churn": "E[Y(1)-Y(0)|X]; negative is beneficial",
                              "absolute_churn_reduction": "p0_churn-p1_churn; positive is beneficial"}}
    (PROCESSED_DIR / "feature_contract.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()

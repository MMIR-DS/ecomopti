# src/ecomopti/phase1/preprocess.py
"""
Preprocessing: All transformation logic in ONE place (DRY principle).

CRITICAL DESIGN:
- Numeric features: median imputation (NO scaling to preserve monetary interpretation)
- Categorical features: impute THEN encode to handle missing values
- Metadata columns: passed through unchanged (E, T, customerID)
- Leakage prevention: TotalCharges dropped BEFORE any modeling
"""

import logging

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .config import METADATA_COLS, RAW_CATEGORICAL_COLS, RAW_NUMERIC_COLS

logger = logging.getLogger("phase1.preprocess")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the public snapshot and derive exploratory survival fields.

    E is current Churn status; T is reported tenure in months. The source
    has no event dates, account-start dates, or documented extraction date
    or cohort design, so the time origin and censoring interpretation remain
    assumptions.

    Tenure is required because it defines both the survival duration T and a
    numeric model feature. Missing, non-numeric, or fractional tenure cannot
    be reconstructed from this snapshot and is rejected rather than imputed
    to zero (which would invent a duration).
    """
    df = df.copy()

    tenure = pd.to_numeric(df["tenure"], errors="coerce")
    invalid_tenure = tenure.isna()
    if invalid_tenure.any():
        count = int(invalid_tenure.sum())
        raise ValueError(
            f"Found {count} missing or non-numeric tenure values; "
            "tenure is required to derive the survival duration and cannot "
            "be imputed from this snapshot."
        )
    if (tenure % 1 != 0).any():
        raise ValueError("tenure must contain whole-month values.")

    # Keep the source feature and derived duration on the same validated scale.
    df["tenure"] = tenure.astype(int)

    # Convert TotalCharges to numeric (handles blanks and strings), then drop
    # it to prevent future-information leakage into downstream models.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.drop(columns=["TotalCharges"])

    # Snapshot-derived fields for exploratory survival analysis, not dated
    # event records.
    df["E"] = (df["Churn"].str.lower() == "yes").astype(int)
    df["T"] = df["tenure"].astype(int)

    logger.info(
        "Cleaned data: %s rows, TotalCharges dropped, E/T targets created",
        len(df),
    )
    return df


def get_feature_preprocessor() -> ColumnTransformer:
    """
    Define preprocessing pipeline for FEATURES ONLY (not metadata).

    Returns an unfitted ColumnTransformer ready for fitting on training data.
    It must be fitted BEFORE transforming any splits.
    """
    # Impute numeric features without scaling monetary values.
    numeric_transformer = SimpleImputer(strategy="median")

    # Impute, then encode categorical features to handle missing categories.
    categorical_transformer = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, RAW_NUMERIC_COLS),
            ("cat", categorical_transformer, RAW_CATEGORICAL_COLS),
        ],
        verbose_feature_names_out=False,
    )


def transform_split(
    df: pd.DataFrame, preprocessor: ColumnTransformer
) -> pd.DataFrame:
    """
    Transform a raw split into processed format.

    1. Separate metadata (E, T, customerID) from features.
    2. Transform features only using the fitted preprocessor.
    3. Recombine metadata and processed features.
    """
    metadata = df[METADATA_COLS]
    features = df.drop(columns=METADATA_COLS)

    X_processed = pd.DataFrame(
        preprocessor.transform(features),
        columns=preprocessor.get_feature_names_out(),
        index=metadata.index,
    )

    # Metadata first: survival libraries expect E and T before features.
    return pd.concat([metadata, X_processed], axis=1)

# tests/test_phase1.py
"""Phase 1 unit tests."""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from ecomopti.phase1.config import (  # noqa: E402
    METADATA_COLS,
    RAW_CATEGORICAL_COLS,
    RAW_NUMERIC_COLS,
)
from ecomopti.phase1.preprocess import (  # noqa: E402
    clean_data,
    get_feature_preprocessor,
    transform_split,
)
from ecomopti.phase1.schemas import validate_cleaned  # noqa: E402

logging.basicConfig(level=logging.WARNING)


@pytest.fixture
def sample_raw_data():
    """Create valid-tenure raw data with other missing feature values."""
    return pd.DataFrame(
        {
            "customerID": ["C1", "C2", "C3", "C4"],
            "gender": ["Male", "Female", "Male", "Female"],
            "SeniorCitizen": [0, 1, 0, 1],
            "Partner": ["Yes", "No", "Yes", "No"],
            "Dependents": ["No", "Yes", "No", np.nan],
            "tenure": [1, 12, 24, 36],
            "PhoneService": ["Yes", "Yes", "No", "Yes"],
            "MultipleLines": ["No", "Yes", np.nan, "No"],
            "InternetService": ["DSL", "Fiber optic", "DSL", "No"],
            "OnlineSecurity": ["No", "Yes", "No", np.nan],
            "OnlineBackup": ["Yes", "No", np.nan, "Yes"],
            "DeviceProtection": ["No", "Yes", "No", "No"],
            "TechSupport": ["No", "No", "Yes", "Yes"],
            "StreamingTV": ["Yes", "No", "Yes", np.nan],
            "StreamingMovies": ["No", "Yes", "No", "Yes"],
            "Contract": [
                "Month-to-month",
                "One year",
                "Two year",
                "Month-to-month",
            ],
            "PaperlessBilling": ["Yes", "No", "Yes", "No"],
            "PaymentMethod": [
                "Electronic check",
                "Mailed check",
                "Bank transfer",
                "Credit card",
            ],
            "MonthlyCharges": [29.85, 56.95, 65.0, 70.35],
            "TotalCharges": ["29.85", "657.3", "", "892.1"],
            "Churn": ["No", "Yes", "No", "Yes"],
        }
    )


class TestCleanData:
    def test_creates_targets_drops_total_charges_and_validates(self, sample_raw_data):
        """Targets and source tenure must satisfy the downstream schema."""
        cleaned = clean_data(sample_raw_data)

        assert "E" in cleaned.columns
        assert "T" in cleaned.columns
        assert "TotalCharges" not in cleaned.columns
        assert cleaned["E"].tolist() == [0, 1, 0, 1]
        assert cleaned["T"].tolist() == [1, 12, 24, 36]
        assert cleaned["tenure"].tolist() == [1, 12, 24, 36]

        # Exercise the same validation contract used by the full pipeline.
        validated = validate_cleaned(cleaned)
        pd.testing.assert_frame_equal(validated, cleaned)

    @pytest.mark.parametrize(
        "bad_tenure",
        [
            [1, 12, 24, np.nan],
            [1, 12, 24, "unknown"],
            [1, 12, 24, 36.5],
        ],
        ids=["missing", "non_numeric", "fractional"],
    )
    def test_rejects_unrecoverable_tenure(self, sample_raw_data, bad_tenure):
        """Missing or invalid duration must fail before schema validation."""
        sample_raw_data["tenure"] = bad_tenure
        with pytest.raises(ValueError, match="tenure"):
            clean_data(sample_raw_data)


class TestSeniorCitizenEncoding:
    def test_senior_citizen_is_numeric(self):
        assert "SeniorCitizen" in RAW_NUMERIC_COLS
        assert "SeniorCitizen" not in RAW_CATEGORICAL_COLS


class TestPreprocessor:
    def test_preprocessor_configuration(self):
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline

        preprocessor = get_feature_preprocessor()
        assert isinstance(preprocessor, ColumnTransformer)

        transformer_names = [name for name, _, _ in preprocessor.transformers]
        assert "num" in transformer_names
        assert "cat" in transformer_names

        numeric_transformer = preprocessor.transformers[0][1]
        assert isinstance(numeric_transformer, SimpleImputer)
        assert numeric_transformer.strategy == "median"

        categorical_transformer = preprocessor.transformers[1][1]
        assert isinstance(categorical_transformer, Pipeline)
        assert categorical_transformer.steps[0][0] == "imputer"
        assert categorical_transformer.steps[1][0] == "encoder"


class TestTransformSplit:
    @pytest.fixture
    def fitted_preprocessor(self, sample_raw_data):
        cleaned = clean_data(sample_raw_data)
        preprocessor = get_feature_preprocessor()
        preprocessor.fit(cleaned.drop(columns=METADATA_COLS))
        return preprocessor

    def test_transform_split_preserves_metadata(
        self, sample_raw_data, fitted_preprocessor
    ):
        cleaned = clean_data(sample_raw_data)
        processed = transform_split(cleaned, fitted_preprocessor)

        for column in METADATA_COLS:
            assert column in processed.columns

        pd.testing.assert_series_equal(
            processed["E"], cleaned["E"], check_names=False
        )
        pd.testing.assert_series_equal(
            processed["T"], cleaned["T"], check_names=False
        )
        pd.testing.assert_series_equal(
            processed["customerID"], cleaned["customerID"], check_names=False
        )

    def test_transform_split_creates_encoded_features(
        self, sample_raw_data, fitted_preprocessor
    ):
        cleaned = clean_data(sample_raw_data)
        processed = transform_split(cleaned, fitted_preprocessor)

        assert processed.shape[1] > len(METADATA_COLS)
        feature_cols = processed.drop(columns=METADATA_COLS)
        assert all(
            feature_cols.dtypes.apply(lambda dtype: np.issubdtype(dtype, np.number))
        )
        assert not processed.isna().any().any()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

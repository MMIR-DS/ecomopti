# src/ecomopti/phase1/pipeline.py

"""
Phase 1 Pipeline: Orchestrates preprocessing end-to-end with robust error handling.

DATA FLOW:
raw CSV → clean_data() → validate_cleaned() → stratified split → 
fit preprocessor on train → transform all splits → validate_processed() → 
save CSVs + artifacts + manifest
"""

import logging
import joblib
import pandas as pd
import shutil
import os
import tempfile
import uuid
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
from sklearn.model_selection import train_test_split
from .config import ROOT, RAW_DIR, SPLITS_DIR, ARTIFACTS_DIR, RANDOM_STATE, METADATA_COLS, ensure_dirs
from .preprocess import clean_data, get_feature_preprocessor, transform_split
from .schemas import validate_cleaned, validate_processed

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("phase1.pipeline")

# Immutable public Telco snapshot contract for the tracked portfolio dataset.
EXPECTED_RAW_ROW_COUNT = 7043
EXPECTED_RAW_SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"

def _publish_outputs(staged_splits: Path, staged_artifacts: Path) -> None:
    """Publish both Phase 1 output directories with rollback on a failed swap."""
    targets = ((staged_splits, SPLITS_DIR), (staged_artifacts, ARTIFACTS_DIR))
    backups = {}
    published = []
    try:
        for staged, target in targets:
            target.parent.mkdir(parents=True, exist_ok=True)
            backup = target.with_name(f".{target.name}.backup-{uuid.uuid4().hex}")
            if target.exists():
                os.replace(target, backup)
                backups[target] = backup
            os.replace(staged, target)
            published.append(target)
    except Exception:
        for target in reversed(published):
            if target.exists():
                shutil.rmtree(target)
        for target, backup in backups.items():
            if backup.exists():
                os.replace(backup, target)
        raise
    for backup in backups.values():
        if backup.exists():
            shutil.rmtree(backup)


def run_pipeline(raw_filename: str = "telco.csv"):
    """Build Phase 1 outputs in isolation and publish only after validation."""
    from pathlib import PurePath
    if PurePath(raw_filename).name != raw_filename:
        raise ValueError(f"Invalid filename (path traversal detected): {raw_filename}")

    manifest = {
        "run_timestamp": datetime.now(timezone.utc).isoformat(),
        "raw_filename": raw_filename,
        "random_state": RANDOM_STATE,
        "survival_target_provenance": {
            "source": "public Telco churn snapshot",
            "event_indicator": "Churn == Yes",
            "duration_months": "reported tenure",
            "missing_tenure_handling": "missing, non-numeric, or fractional tenure values are rejected; no duration is imputed",
            "assumed_time_origin": "customer account start; not independently verifiable from this file",
            "censoring_interpretation": "Churn == No is treated as right-censored at reported tenure",
            "event_dates_available": False,
            "account_start_dates_available": False,
            "snapshot_or_extraction_date_available": False,
            "cohort_sampling_design_documented": False,
            "interpretation": (
                "Exploratory snapshot-derived survival modeling only. The time origin, "
                "censoring mechanism, and cohort sampling design are not independently "
                "validated; prevalent-cohort/length bias may affect inference."
            ),
        },
    }

    ensure_dirs()
    raw_path = RAW_DIR / raw_filename
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw data not found: {raw_path}")
    with open(raw_path, "rb") as f:
        raw_sha256 = hashlib.sha256(f.read()).hexdigest()
    if raw_filename == "telco.csv" and raw_sha256 != EXPECTED_RAW_SHA256:
        raise ValueError(
            "Tracked Telco snapshot SHA-256 mismatch. Update the data provenance contract "
            "deliberately before using a different source snapshot."
        )
    manifest["raw_data_sha256"] = raw_sha256
    manifest["expected_raw_row_count"] = (
        EXPECTED_RAW_ROW_COUNT if raw_filename == "telco.csv" else None
    )
    manifest["expected_raw_sha256"] = (
        EXPECTED_RAW_SHA256 if raw_filename == "telco.csv" else None
    )
    df_raw = pd.read_csv(raw_path)
    if raw_filename == "telco.csv" and len(df_raw) != EXPECTED_RAW_ROW_COUNT:
        raise ValueError(
            "Tracked Telco snapshot row count mismatch: expected {}, found {}.".format(
                EXPECTED_RAW_ROW_COUNT, len(df_raw)
            )
        )

    # The staging directory is on the same filesystem as final outputs. A failed
    # build leaves the last successful split and artifact directories untouched.
    with tempfile.TemporaryDirectory(prefix=".ecomopti-phase1-", dir=ROOT) as temp_dir:
        staging_root = Path(temp_dir)
        staged_splits = staging_root / "splits"
        staged_artifacts = staging_root / "artifacts"
        staged_splits.mkdir()
        staged_artifacts.mkdir()

        df = clean_data(df_raw)
        validate_cleaned(df)
        train, temp = train_test_split(
            df, test_size=0.3, random_state=RANDOM_STATE, stratify=df["E"]
        )
        val, test = train_test_split(
            temp, test_size=0.5, random_state=RANDOM_STATE, stratify=temp["E"]
        )

        preprocessor = get_feature_preprocessor()
        preprocessor.fit(train.drop(columns=METADATA_COLS))
        for split_name, df_split in (("train", train), ("val", val), ("test", test)):
            processed = transform_split(df_split, preprocessor)
            validate_processed(processed)
            processed.to_csv(staged_splits / f"{split_name}.csv", index=False)

        joblib.dump(preprocessor, staged_artifacts / "preprocessor.pkl")
        joblib.dump(preprocessor.named_transformers_["cat"], staged_artifacts / "categorical_pipeline.pkl")
        joblib.dump(preprocessor.named_transformers_["num"], staged_artifacts / "numeric_imputer.pkl")
        feature_names = [str(name) for name in preprocessor.get_feature_names_out()]
        manifest.update({
            "train_rows": len(train),
            "val_rows": len(val),
            "test_rows": len(test),
            "churn_rate_train": float(train["E"].mean()),
            "churn_rate_val": float(val["E"].mean()),
            "churn_rate_test": float(test["E"].mean()),
            "feature_count": len(feature_names),
            "feature_names": feature_names,
            "feature_schema_sha256": hashlib.sha256(
                json.dumps(feature_names, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
            "split_artifacts": {
                name: {
                    "rows": int(len(pd.read_csv(staged_splits / f"{name}.csv"))),
                    "sha256": hashlib.sha256(
                        (staged_splits / f"{name}.csv").read_bytes()
                    ).hexdigest(),
                }
                for name in ("train", "val", "test")
            },
            "preprocessor_sha256": hashlib.sha256(
                (staged_artifacts / "preprocessor.pkl").read_bytes()
            ).hexdigest(),
            "artifact_layout_version": 2,
            "artifact_names": {
                "categorical_pipeline": "categorical_pipeline.pkl",
                "numeric_imputer": "numeric_imputer.pkl",
                "preprocessor": "preprocessor.pkl",
            },
        })
        (staged_artifacts / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )

        for split_name in ("train", "val", "test"):
            validate_processed(pd.read_csv(staged_splits / f"{split_name}.csv"))
        required = ("preprocessor.pkl", "categorical_pipeline.pkl", "numeric_imputer.pkl", "manifest.json")
        if not all((staged_artifacts / name).is_file() for name in required):
            raise RuntimeError("Phase 1 staging is incomplete; existing outputs were preserved.")

        _publish_outputs(staged_splits, staged_artifacts)

    logger.info("PHASE 1 COMPLETE")

if __name__ == "__main__":
    run_pipeline()
"""Tests for Phase 2 synthetic truth and snapshot churn classification."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from ecomopti.phase2.classification import train_telco_classifier
from ecomopti.phase2.synthetic.classification import (
    generate_classification_data, write_classification_dataset,
)
from ecomopti.phase2.synthetic.survival import generate_survival_data, write_survival_dataset


def test_synthetic_classification_is_deterministic_and_probabilities_valid():
    first = generate_classification_data(n=1200, seed=19)
    second = generate_classification_data(n=1200, seed=19)
    pd.testing.assert_frame_equal(first, second)
    assert first["churn_probability_true"].between(0, 1).all()
    assert first["Churn"].isin([0, 1]).all()
    assert first["customerID"].is_unique


def test_synthetic_classification_rejects_invalid_configuration():
    with pytest.raises(ValueError, match="n must"):
        generate_classification_data(n=100)
    with pytest.raises(ValueError, match="scenario"):
        generate_classification_data(n=500, scenario="unknown")


@pytest.mark.parametrize("scenario", ["weibull_ph", "weibull_non_ph"])
def test_synthetic_survival_truth_and_censoring_are_consistent(scenario):
    frame = generate_survival_data(n=1000, seed=23, scenario=scenario)
    assert (frame["event_time_true"] > 0).all()
    assert (frame["censor_time"] > 0).all()
    assert (frame["time"] > 0).all()
    np.testing.assert_allclose(
        frame["time"].to_numpy(),
        np.minimum(frame["event_time_true"], frame["censor_time"]).to_numpy(),
    )
    expected_event = (frame["event_time_true"] <= frame["censor_time"]).astype(int)
    np.testing.assert_array_equal(frame["event_observed"], expected_event)
    for column in ("survival_true_6", "survival_true_12", "survival_true_24"):
        assert frame[column].between(0, 1).all()


def test_non_ph_survival_generator_is_deterministic():
    a = generate_survival_data(n=600, seed=29, scenario="weibull_non_ph")
    b = generate_survival_data(n=600, seed=29, scenario="weibull_non_ph")
    pd.testing.assert_frame_equal(a, b)


def test_synthetic_writers_create_disjoint_splits_and_verified_manifests(tmp_path):
    cls_dir = tmp_path / "classification"
    surv_dir = tmp_path / "survival"
    cls_manifest = write_classification_dataset(cls_dir, n=1200, seed=37)
    surv_manifest = write_survival_dataset(surv_dir, n=1200, seed=37)

    for directory, manifest in ((cls_dir, cls_manifest), (surv_dir, surv_manifest)):
        frames = {name: pd.read_csv(directory / f"{name}.csv") for name in ("train", "val", "test")}
        ids = [set(frame["customerID"]) for frame in frames.values()]
        assert ids[0].isdisjoint(ids[1])
        assert ids[0].isdisjoint(ids[2])
        assert ids[1].isdisjoint(ids[2])
        saved = json.loads((directory / "manifest.json").read_text())
        assert saved["schema_version"] == manifest["schema_version"]
        for split in ("train", "val", "test"):
            digest = hashlib.sha256((directory / f"{split}.csv").read_bytes()).hexdigest()
            assert digest == saved["files"][split]["sha256"]


def _classification_splits(seed=31):
    rng = np.random.default_rng(seed)
    result = {}
    for name, n in (("train", 700), ("val", 250), ("test", 250)):
        x1, x2 = rng.normal(size=n), rng.normal(size=n)
        p = 1 / (1 + np.exp(-(-1.0 + 1.1 * x1 - 0.6 * x2)))
        y = rng.binomial(1, p)
        if len(np.unique(y)) != 2:
            y[0], y[1] = 0, 1
        result[name] = pd.DataFrame({
            "customerID": [f"{name}-{i}" for i in range(n)],
            "E": y, "T": rng.uniform(1, 60, size=n),
            "feature_x1": x1, "feature_x2": x2,
        })
    return result


def test_snapshot_classifier_excludes_metadata_and_writes_provenance(tmp_path):
    metrics = train_telco_classifier(_classification_splits(), tmp_path)
    assert metrics["selected_model"] in {"logistic_regression", "hist_gradient_boosting"}
    assert "customerID" not in metrics["feature_columns"]
    assert "E" not in metrics["feature_columns"]
    assert "T" not in metrics["feature_columns"]
    assert metrics["decision_grade"] is False
    assert "not a prospective" in metrics["target_interpretation"]
    for split in ("val", "test"):
        path = tmp_path / "artifacts" / f"churn_predictions_{split}.csv"
        output = pd.read_csv(path)
        assert set(output.columns) == {
            "customerID", "observed_churn", "snapshot_churn_probability", "model", "split"
        }
        assert output["snapshot_churn_probability"].between(0, 1).all()
    saved = json.loads(
        (tmp_path / "models" / "churn_classification_metrics.json").read_text()
    )
    assert saved["selected_model"] == metrics["selected_model"]
    provenance = saved["artifact_provenance"]
    assert set(provenance) == {
        "phase1_manifest_sha256",
        "validation_split_sha256",
        "validation_prediction_sha256",
        "selected_model_sha256",
        "feature_schema_sha256",
        "validation_customer_ids_sha256",
    }
    assert provenance["phase1_manifest_sha256"] is None
    assert all(
        len(value) == 64
        for key, value in provenance.items()
        if key != "phase1_manifest_sha256"
    )


def test_snapshot_classifier_rejects_overlapping_customer_ids():
    splits = _classification_splits()
    splits["val"].loc[0, "customerID"] = splits["train"].loc[0, "customerID"]
    with pytest.raises(ValueError, match="overlap"):
        train_telco_classifier(splits, ".")

"""Smoke-test the Phase 3 pilot script orchestration outside GitHub Actions."""
import importlib.util
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_phase3_exploratory_pilot.py"
SPEC = importlib.util.spec_from_file_location("phase3_exploratory_pilot", SCRIPT)
PILOT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PILOT)


def test_pilot_script_writes_nonconfirmatory_manifest_from_phase1_splits(tmp_path, monkeypatch):
    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    frames = {
        "train": pd.DataFrame({"customerID": ["T1"], "tenure": [2], "MonthlyCharges": [50.0]}),
        "val": pd.DataFrame({"customerID": ["V1"], "tenure": [5], "MonthlyCharges": [60.0]}),
        "test": pd.DataFrame({"customerID": ["X1"], "tenure": [8], "MonthlyCharges": [70.0]}),
    }
    for name, frame in frames.items():
        frame.to_csv(split_dir / f"{name}.csv", index=False)

    base = {
        "splits": {name: frame.copy() for name, frame in frames.items()},
        "manifest": {"feature_names": ["tenure", "MonthlyCharges"], "status": "synthetic"},
    }
    captured = {}
    report_dir = tmp_path / "report"

    monkeypatch.setattr(PILOT, "PHASE1_SPLITS_DIR", split_dir)
    monkeypatch.setattr(PILOT, "BASE_OUTPUT_DIR", tmp_path / "base")
    monkeypatch.setattr(PILOT, "REPORT_DIR", report_dir)
    monkeypatch.setattr(PILOT, "generate_v2_splits", lambda *args, **kwargs: base)

    def fake_suite(**kwargs):
        captured.update(kwargs)
        expected = (
            len(PILOT.SCENARIOS)
            * len(PILOT.PARAMETER_SEEDS)
            * len(PILOT.RANDOM_SEEDS)
            * len(PILOT.MODEL_SEEDS)
        )
        return {
            "total_replicates": expected,
            "decision_grade": False,
            "confirmatory": False,
            "suite_status": "exploratory_only_not_preregistered",
            "scenario_names": list(PILOT.SCENARIOS),
            "summary_file": str(report_dir / "summary.json"),
        }

    monkeypatch.setattr(PILOT, "run_meta_learner_benchmark_suite", fake_suite)
    PILOT.main()

    manifest = json.loads((report_dir / "pilot_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "exploratory_pilot_only"
    assert manifest["decision_grade"] is False
    assert manifest["confirmatory"] is False
    assert manifest["evaluation_split"] == "validation"
    assert manifest["test_split_evaluated"] is False
    assert manifest["seed_design"]["total_replicates"] == 96
    assert manifest["seed_design"]["model_seeds"] == [7, 17, 27]
    assert captured["historical_train"].equals(frames["train"])
    assert captured["feature_names"] == ["tenure", "MonthlyCharges"]
    assert captured["base_splits"] is base["splits"]
    assert captured["parameter_seeds"] == PILOT.PARAMETER_SEEDS
    assert captured["random_seeds"] == PILOT.RANDOM_SEEDS
    assert captured["model_seeds"] == PILOT.MODEL_SEEDS
    assert captured["capacity_fractions"] == (0.05, 0.10, 0.20)

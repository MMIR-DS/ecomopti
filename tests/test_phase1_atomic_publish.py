"""Regression tests for transactional Phase 1 artifact publication."""
import os
from pathlib import Path

import pytest

from ecomopti.phase1 import pipeline


def test_publish_outputs_rolls_back_both_directories_on_second_swap_failure(tmp_path, monkeypatch):
    old_splits = tmp_path / "published-splits"
    old_artifacts = tmp_path / "published-artifacts"
    staged_splits = tmp_path / "staged-splits"
    staged_artifacts = tmp_path / "staged-artifacts"
    for directory, marker in (
        (old_splits, "old-splits"),
        (old_artifacts, "old-artifacts"),
        (staged_splits, "new-splits"),
        (staged_artifacts, "new-artifacts"),
    ):
        directory.mkdir()
        (directory / "marker.txt").write_text(marker)

    monkeypatch.setattr(pipeline, "SPLITS_DIR", old_splits)
    monkeypatch.setattr(pipeline, "ARTIFACTS_DIR", old_artifacts)
    real_replace = os.replace
    injected = {"done": False}

    def fail_once(source, destination):
        if Path(source) == staged_artifacts and not injected["done"]:
            injected["done"] = True
            raise OSError("injected second-directory publish failure")
        return real_replace(source, destination)

    monkeypatch.setattr(pipeline.os, "replace", fail_once)
    with pytest.raises(OSError, match="injected"):
        pipeline._publish_outputs(staged_splits, staged_artifacts)

    assert (old_splits / "marker.txt").read_text() == "old-splits"
    assert (old_artifacts / "marker.txt").read_text() == "old-artifacts"
    assert not list(tmp_path.glob(".*.backup-*"))

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def _load_script(name: str):
    path = SCRIPTS / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


RUNNER = _load_script("run_phase3_gate2_v2_selection_screen.py")
AGGREGATOR = _load_script("aggregate_phase3_gate2_v2_selection_shards.py")


def test_selection_shard_plan_covers_exact_registered_partition():
    ranges = AGGREGATOR.expected_shard_ranges()
    assert len(ranges) == 13
    assert ranges[0] == (550, 650)
    assert ranges[-1] == (1750, 1850)
    assert all(stop - start == 100 for start, stop in ranges)
    assert [value for start, stop in ranges for value in range(start, stop)] == list(range(550, 1850))


def test_selection_runner_rejects_replicates_outside_registered_partition():
    with pytest.raises(ValueError, match="registered 550-1849"):
        RUNNER.run_selection_screen(
            pd.DataFrame(),
            selected_config_path="unused.json",
            output_path="unused.json",
            replicate_start=549,
            replicate_stop=550,
        )


def test_selection_runner_rejects_empty_scenario_shard():
    with pytest.raises(ValueError, match="scenario_ids must be non-empty"):
        RUNNER.run_selection_screen(
            pd.DataFrame(),
            selected_config_path="unused.json",
            output_path="unused.json",
            replicate_start=550,
            replicate_stop=551,
            scenario_ids=(),
        )


def test_aggregator_rejects_missing_shards():
    with pytest.raises(AssertionError, match="shard coverage incomplete"):
        AGGREGATOR.aggregate_shard_reports([])

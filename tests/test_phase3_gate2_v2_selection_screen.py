import importlib.util
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "run_phase3_gate2_v2_selection_screen.py"
)
SPEC = importlib.util.spec_from_file_location("gate2_v2_selection_screen", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_pre_registered_coverage_count_cutoff_is_exact():
    assert MODULE.COVERAGE_SUCCESS_MIN == 1189
    assert MODULE._cp_coverage_lower(1189, 1300) >= 0.90
    assert MODULE._cp_coverage_lower(1188, 1300) < 0.90


def test_pre_registered_false_action_count_cutoff_is_exact():
    assert MODULE.FALSE_ACTION_COUNT_MAX == 39
    assert 39 / 1300 <= MODULE.FALSE_ACTION_RATE_MAX
    assert 40 / 1300 > MODULE.FALSE_ACTION_RATE_MAX


def test_selection_screen_seed_streams_are_separate_from_nested_diagnostic():
    assert MODULE.TRAINING_REPLICATE_START == 550
    assert MODULE.TRAINING_REPLICATE_STOP == 1850
    assert MODULE.N_REPLICATES == 1300
    assert MODULE.EVALUATION_STREAM_ID == 2
    assert MODULE.BOOTSTRAP_STREAM_ID == 400

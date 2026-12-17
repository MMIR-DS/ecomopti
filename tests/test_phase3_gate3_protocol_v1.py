import numpy as np
import pytest

from ecomopti.phase3.research.gate3_protocol_v1 import (
    CALIBRATION_STREAM,
    GENERATION_STREAM,
    REPLICATE_START,
    REPLICATE_STOP,
    ROOT_SEED,
    SCENARIOS,
    SCENARIO_IDS,
    assignment_diagnostics,
    derive_gate3_seed,
    effective_sample_size,
    protocol_manifest,
    validate_protocol,
)


def test_protocol_matrix_is_unique_and_has_expected_exposure_boundaries():
    validate_protocol()
    assert len(SCENARIO_IDS) == len(set(SCENARIO_IDS))
    assert sum(row.partition_origin == "development" for row in SCENARIOS) == 6
    exposed = [row for row in SCENARIOS if row.exposure_class != "registered_development"]
    assert exposed
    assert all(row.exposure_class == "exposed_stress_only_not_blind_holdout" for row in exposed)
    assert any(row.assignment_regime == "latent_confounding" for row in SCENARIOS)
    assert any(row.assignment_regime == "structural_nonoverlap" for row in SCENARIOS)


def test_identification_labels_do_not_conflate_weak_overlap_and_nonidentification():
    labels = {row.assignment_regime: row.identification_status for row in SCENARIOS}
    assert "weak_support" in labels["poor_overlap"]
    assert "not_identified" in labels["latent_confounding"]
    assert "positivity_violation" in labels["structural_nonoverlap"]
    assert "identified_under" in labels["observed_confounding"]


def test_gate3_seed_namespace_is_deterministic_and_stream_separated():
    a = derive_gate3_seed(1, 2, CALIBRATION_STREAM)
    assert a == derive_gate3_seed(1, 2, CALIBRATION_STREAM)
    assert a != derive_gate3_seed(1, 2, GENERATION_STREAM)
    assert a != derive_gate3_seed(2, 2, CALIBRATION_STREAM)
    assert ROOT_SEED != 20261215


@pytest.mark.parametrize("bad", [-1, 1.5, True])
def test_seed_rejects_invalid_coordinates(bad):
    with pytest.raises(ValueError):
        derive_gate3_seed(bad, 0, 0)


def test_effective_sample_size_handles_zero_and_concentrated_weights():
    assert effective_sample_size([]) == 0.0
    assert effective_sample_size([1, 1, 1, 1]) == pytest.approx(4.0)
    assert effective_sample_size([1, 0, 0, 0]) == pytest.approx(1.0)


def test_assignment_diagnostics_detect_structural_positivity_failure():
    result = assignment_diagnostics(
        assignment=[0, 0, 1, 1],
        propensity=[0.0, 0.2, 0.8, 1.0],
    )
    assert result["fraction_structural_zero_or_one"] == pytest.approx(0.5)
    assert result["treated_count"] == 2
    assert result["control_count"] == 2
    assert result["treated_weight_ess"] > 0
    assert result["control_weight_ess"] > 0


def test_protocol_manifest_is_exploratory_and_blocks_gate4_holdout_claims():
    manifest = protocol_manifest()
    assert manifest["confirmatory"] is False
    assert manifest["decision_grade"] is False
    assert manifest["gate2_acceptance_data_access"] is False
    assert manifest["blind_gate4_holdout_access"] is False
    assert manifest["replicate_indices"] == [REPLICATE_START, REPLICATE_STOP - 1]
    assert manifest["not_yet_specified_for_final_gate3"]

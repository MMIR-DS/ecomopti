from __future__ import annotations

from ecomopti.phase3.research.gate3_protocol_v1 import SCENARIOS, derive_gate3_seed
from ecomopti.phase3.research.abstention_policy_v1 import SUPPORTED_LEARNERS
from scripts.run_phase3_gate3_inference_pilot import (
    _config,
    _coverage_assessable,
    _cp_lower,
    _cp_upper,
    _summarize_scenario,
)


def test_gate3_inference_pilot_uses_all_registered_scenarios():
    assert len(SCENARIOS) == 16
    assert len({scenario.scenario_id for scenario in SCENARIOS}) == 16


def test_identification_boundary_separates_latent_and_structural_nonoverlap():
    assert _coverage_assessable(
        "identified_under_randomization_or_correctly_measured_exchangeability_and_positivity"
    )
    assert _coverage_assessable(
        "weak_support_overlap_sensitivity_not_automatic_nonidentification"
    )
    assert not _coverage_assessable("not_identified_from_observed_covariates_by_design")
    assert not _coverage_assessable("positivity_violation_not_identified_for_full_target_population")


def test_gate3_scenario_config_preserves_frozen_gate2_economics():
    scenario = next(s for s in SCENARIOS if s.scenario_id == "dev_observed_smooth")
    config = _config(scenario, 12345)
    assert config.assignment_regime == "observed_confounding"
    assert config.effect_regime == "smooth_heterogeneous"
    assert config.assignment_rate == 0.35
    assert config.effect_amplitude == 0.04
    assert config.treatment_value == 100.0
    assert config.treatment_cost == 2.0
    assert config.seed == 12345


def test_gate3_seed_streams_are_unique_and_separate_from_dgp_characterization():
    scenario_indices = range(len(SCENARIOS))
    for stream in (101, 102, 103, 104, 110, 120, 121, 122, 123, 124):
        values = {
            derive_gate3_seed(i, replicate, stream)
            for i in scenario_indices
            for replicate in range(100)
        }
        assert len(values) == 1600
        assert not values.intersection({
            derive_gate3_seed(i, replicate, old_stream)
            for i in scenario_indices
            for replicate in range(100)
            for old_stream in (11, 17)
        })


def test_scenario_summary_marks_nonidentified_coverage_as_descriptive_only():
    scenario = next(s for s in SCENARIOS if s.scenario_id == "gate3_latent_confounding_exact_null")
    row = {
        "joint_covered": True,
        "false_action": False,
        "selected_policy_true_value_per_eligible": 0.0,
        "oracle_policy_true_value_per_eligible": 0.0,
        "regret_vs_oracle_per_eligible": 0.0,
        "selected_fraction": 0.0,
        "harmful_treatment_fraction_selected": 0.0,
        "selected_policy": "no_action",
        "policies": {
            kind: {"covered": True, "standard_error": 0.1}
            for kind in SUPPORTED_LEARNERS
        },
    }
    summary = _summarize_scenario([row] * 10, scenario)
    assert summary["coverage_assessable_under_registered_identification_label"] is False
    assert "not an identification-valid coverage gate" in summary["joint_coverage_interpretation"]
    assert summary["exact_null_false_action_count"] == 0


def test_exact_null_false_action_is_reported_without_gate_verdict():
    scenario = next(s for s in SCENARIOS if s.scenario_id == "dev_randomized_null")
    row = {
        "joint_covered": True,
        "false_action": True,
        "selected_policy_true_value_per_eligible": -0.01,
        "oracle_policy_true_value_per_eligible": 0.0,
        "regret_vs_oracle_per_eligible": 0.01,
        "selected_fraction": 0.1,
        "harmful_treatment_fraction_selected": 0.0,
        "selected_policy": "s",
        "policies": {
            kind: {"covered": True, "standard_error": 0.1}
            for kind in SUPPORTED_LEARNERS
        },
    }
    summary = _summarize_scenario([row] * 10, scenario)
    assert summary["exact_null_false_action_count"] == 10
    assert summary["exact_null_false_action_rate"] == 1.0
    assert "pass" not in str(summary).lower()


def test_clopper_pearson_descriptive_bounds_are_ordered():
    assert 0.0 < _cp_lower(95, 100) < 0.95
    assert 0.05 < _cp_upper(5, 100) < 0.2

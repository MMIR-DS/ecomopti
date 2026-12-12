"""Predeclared mechanism-family registry for modular Phase 3 simulator v1.

The partition is by causal mechanism family, not by customer-row split.
Development families may be used for fitting; validation families may be used
for model/policy selection; locked-test families must remain untouched until
the analysis protocol, metrics, thresholds, and seed precision plan are frozen.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Tuple

from .simulator_v1 import ASSIGNMENT_REGIMES, EFFECT_REGIMES, SimulatorConfig


REGISTRY_VERSION = "1.1.0"
PARTITIONS = ("development", "validation", "locked_test")


@dataclass(frozen=True)
class ScenarioSpec:
    """One predeclared assignment/effect mechanism combination."""

    scenario_id: str
    partition: str
    assignment_regime: str
    assignment_family: str
    effect_regime: str
    effect_family: str
    purpose: str


SCENARIO_SPECS: Tuple[ScenarioSpec, ...] = (
    ScenarioSpec("dev_randomized_null", "development", "randomized", "randomized_assignment", "exact_null", "null_response", "Negative control: a valid policy should not create treatment value."),
    ScenarioSpec("dev_randomized_constant", "development", "randomized", "randomized_assignment", "constant_benefit", "constant_response", "Reference recovery case with no treatment-effect heterogeneity."),
    ScenarioSpec("dev_randomized_smooth", "development", "randomized", "randomized_assignment", "smooth_heterogeneous", "monotone_tanh_response", "Development case with smooth monotone heterogeneity."),
    ScenarioSpec("dev_observed_null", "development", "observed_confounding", "observed_confounding", "exact_null", "null_response", "Negative control under measured confounding."),
    ScenarioSpec("dev_observed_constant", "development", "observed_confounding", "observed_confounding", "constant_benefit", "constant_response", "Recovery case under measured confounding."),
    ScenarioSpec("dev_observed_smooth", "development", "observed_confounding", "observed_confounding", "smooth_heterogeneous", "monotone_tanh_response", "Heterogeneous response under measured confounding."),
    ScenarioSpec("val_poor_overlap_sparse", "validation", "poor_overlap", "weak_overlap_assignment", "sparse_benefit", "sparse_threshold_response", "Selection-only stress test: weak support with sparse benefit."),
    ScenarioSpec("val_nonlinear_piecewise_harm", "validation", "nonlinear_observed_confounding", "nonlinear_observed_assignment", "piecewise_benefit_harm", "piecewise_threshold_response", "Selection-only stress test: nonlinear measured confounding with disjoint benefit/harm regions."),
    ScenarioSpec("locked_latent_interaction", "locked_test", "latent_confounding", "latent_confounding", "nonlinear_interaction", "feature_interaction_response", "Locked stress test: unmeasured confounding and interaction response."),
    ScenarioSpec("locked_latent_nonmonotone", "locked_test", "latent_confounding", "latent_confounding", "nonmonotone", "nonmonotone_response", "Locked stress test: unmeasured confounding and non-monotone response."),
    ScenarioSpec("locked_structural_interaction", "locked_test", "structural_nonoverlap", "structural_nonoverlap_assignment", "nonlinear_interaction", "feature_interaction_response", "Locked stress test: positivity violation and interaction response."),
    ScenarioSpec("locked_structural_nonmonotone", "locked_test", "structural_nonoverlap", "structural_nonoverlap_assignment", "nonmonotone", "nonmonotone_response", "Locked stress test: positivity violation and non-monotone response."),
)


def _family_sets():
    return {
        partition: {
            "assignment": {
                spec.assignment_family
                for spec in SCENARIO_SPECS
                if spec.partition == partition
            },
            "effect": {
                spec.effect_family
                for spec in SCENARIO_SPECS
                if spec.partition == partition
            },
        }
        for partition in PARTITIONS
    }


def validate_registry() -> None:
    """Fail closed if scenario IDs or mechanism-family partitions overlap."""
    ids = [spec.scenario_id for spec in SCENARIO_SPECS]
    if len(ids) != len(set(ids)):
        raise ValueError("scenario_id values must be unique")
    for spec in SCENARIO_SPECS:
        if spec.partition not in PARTITIONS:
            raise ValueError(f"invalid partition: {spec.partition}")
        if spec.assignment_regime not in ASSIGNMENT_REGIMES:
            raise ValueError(f"unsupported assignment regime: {spec.assignment_regime}")
        if spec.effect_regime not in EFFECT_REGIMES:
            raise ValueError(f"unsupported effect regime: {spec.effect_regime}")
        if not spec.assignment_family or not spec.effect_family:
            raise ValueError("mechanism-family identifiers must be non-empty")
    families = _family_sets()
    for left_index, left in enumerate(PARTITIONS):
        for right in PARTITIONS[left_index + 1:]:
            assignment_overlap = families[left]["assignment"] & families[right]["assignment"]
            effect_overlap = families[left]["effect"] & families[right]["effect"]
            if assignment_overlap or effect_overlap:
                raise ValueError(
                    f"mechanism-family leakage between {left} and {right}: "
                    f"assignment={sorted(assignment_overlap)}, effect={sorted(effect_overlap)}"
                )
    if any(not any(spec.partition == part for spec in SCENARIO_SPECS) for part in PARTITIONS):
        raise ValueError("every partition must contain at least one scenario")


def get_scenarios(partition: str = "development") -> Tuple[ScenarioSpec, ...]:
    """Return immutable specs; callers must explicitly request locked_test."""
    validate_registry()
    if partition not in PARTITIONS:
        raise ValueError(f"partition must be one of {PARTITIONS}")
    return tuple(spec for spec in SCENARIO_SPECS if spec.partition == partition)


def make_config(spec: ScenarioSpec, *, seed: int, **overrides) -> SimulatorConfig:
    """Create simulator config from a registry entry and explicit seed."""
    if spec not in SCENARIO_SPECS:
        raise ValueError("spec must be an exact registered ScenarioSpec")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    allowed = {
        "assignment_rate",
        "confounding_strength",
        "overlap_strength",
        "effect_amplitude",
        "treatment_value",
        "treatment_cost",
    }
    unexpected = set(overrides) - allowed
    if unexpected:
        raise ValueError(f"unsupported config overrides: {sorted(unexpected)}")
    return SimulatorConfig(
        assignment_regime=spec.assignment_regime,
        effect_regime=spec.effect_regime,
        seed=seed,
        **overrides,
    )


def registry_manifest() -> dict:
    """Return a deterministic, JSON-serializable protocol manifest."""
    validate_registry()
    families = _family_sets()
    return {
        "registry_version": REGISTRY_VERSION,
        "protocol_status": "predeclared_structure_seed_precision_and_acceptance_gates_pending",
        "partition_semantics": {
            "development": "May be used for model fitting and development decisions.",
            "validation": "May be used for model and policy selection; no locked-test feedback.",
            "locked_test": "No fitting, tuning, threshold selection, or policy redesign after outcomes are inspected.",
        },
        "mechanism_family_partition": {
            partition: {
                "assignment_families": sorted(families[partition]["assignment"]),
                "effect_families": sorted(families[partition]["effect"]),
            }
            for partition in PARTITIONS
        },
        "scenario_specs": [asdict(spec) for spec in SCENARIO_SPECS],
        "counts": {
            partition: sum(spec.partition == partition for spec in SCENARIO_SPECS)
            for partition in PARTITIONS
        },
        "unresolved_before_confirmatory_evaluation": [
            "Independent parameter, assignment/outcome, and model seed axes with a precision-based replicate count.",
            "A training runner that pools development mechanism families without using validation or locked outcomes.",
            "Predeclared primary estimands, policy capacity/budget, minimum effect of interest, metrics, and acceptance thresholds.",
            "Independent covariate-population generation or a precise statement that inference is conditional on the supplied fixed covariates.",
            "Locked-test access control and an immutable protocol/analysis hash before any locked outcomes are evaluated.",
        ],
        "evidence_boundary": "Synthetic known-truth evaluation only; no real-customer causal validity or campaign ROI claim.",
    }


validate_registry()

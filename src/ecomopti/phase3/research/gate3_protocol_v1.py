"""Gate 3 pre-registered exploratory characterization design.

This module deliberately defines no pass/fail thresholds. Gate 3 final
acceptance remains blocked until precision, estimands, and operating
characteristics are separately reviewed and frozen.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Tuple

from .scenario_registry_v1 import get_scenarios

PROTOCOL_ID = "phase3_gate3_robustness_characterization_v1"
PROTOCOL_VERSION = "0.1.0"
STATUS = "exploratory_protocol_no_acceptance_thresholds"
ROOT_SEED = 20261217
REPLICATE_START = 0
REPLICATE_STOP = 100
CALIBRATION_STREAM = 11
GENERATION_STREAM = 17
PROPENSITY_EXTREME_THRESHOLD = 0.05


@dataclass(frozen=True)
class Gate3Scenario:
    scenario_id: str
    partition_origin: str
    assignment_regime: str
    effect_regime: str
    exposure_class: str
    identification_status: str
    purpose: str


def _build_scenarios() -> Tuple[Gate3Scenario, ...]:
    rows = []
    for spec in get_scenarios("development"):
        rows.append(Gate3Scenario(
            spec.scenario_id, "development", spec.assignment_regime,
            spec.effect_regime, "registered_development",
            _identification_status(spec.assignment_regime), spec.purpose,
        ))
    for partition in ("validation", "locked_test"):
        for spec in get_scenarios(partition):
            rows.append(Gate3Scenario(
                spec.scenario_id, partition, spec.assignment_regime,
                spec.effect_regime,
                "exposed_stress_only_not_blind_holdout",
                _identification_status(spec.assignment_regime), spec.purpose,
            ))
    # Exact-null controls under stress assignment regimes make false-action
    # behavior observable without pretending the existing registry contains
    # those combinations. They are derived protocol cases, not registry edits.
    registered_assignment = {
        row.assignment_regime for row in rows
        if row.effect_regime == "exact_null"
    }
    for regime in (
        "nonlinear_observed_confounding",
        "poor_overlap",
        "latent_confounding",
        "structural_nonoverlap",
    ):
        if regime not in registered_assignment:
            rows.append(Gate3Scenario(
                f"gate3_{regime}_exact_null", "derived_stress_control",
                regime, "exact_null", "exposed_stress_only_not_blind_holdout",
                _identification_status(regime),
                "Derived exact-null negative control under a stress assignment mechanism.",
            ))
    return tuple(rows)


def _identification_status(assignment_regime: str) -> str:
    if assignment_regime in {"randomized", "observed_confounding", "nonlinear_observed_confounding"}:
        return "identified_under_randomization_or_correctly_measured_exchangeability_and_positivity"
    if assignment_regime == "poor_overlap":
        return "weak_support_overlap_sensitivity_not_automatic_nonidentification"
    if assignment_regime == "latent_confounding":
        return "not_identified_from_observed_covariates_by_design"
    if assignment_regime == "structural_nonoverlap":
        return "positivity_violation_not_identified_for_full_target_population"
    raise ValueError(f"unclassified assignment regime: {assignment_regime}")


SCENARIOS = _build_scenarios()
SCENARIO_IDS = tuple(row.scenario_id for row in SCENARIOS)


def derive_gate3_seed(scenario_index: int, replicate: int, stream_id: int) -> int:
    """Derive a deterministic seed in a namespace disjoint from Gate 2 roots."""
    import numpy as np

    coordinates = (ROOT_SEED, scenario_index, replicate, stream_id)
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in coordinates):
        raise ValueError("seed coordinates must be non-negative integers")
    sequence = np.random.SeedSequence(list(coordinates))
    return int(sequence.generate_state(1, dtype="uint32")[0])


def effective_sample_size(weights) -> float:
    """Kish effective sample size for non-negative finite weights."""
    import numpy as np

    values = np.asarray(weights, dtype=float).reshape(-1)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("weights must be finite and non-negative")
    if values.size == 0:
        return 0.0
    total = float(values.sum())
    squared = float(np.square(values).sum())
    return float(total * total / squared) if squared > 0.0 else 0.0


def assignment_diagnostics(assignment, propensity) -> dict:
    """Summarize overlap and inverse-probability weight concentration."""
    import numpy as np

    a = np.asarray(assignment, dtype=int).reshape(-1)
    e = np.asarray(propensity, dtype=float).reshape(-1)
    if a.shape != e.shape or a.size == 0:
        raise ValueError("assignment and propensity must be non-empty and aligned")
    if not np.isin(a, [0, 1]).all() or not np.isfinite(e).all():
        raise ValueError("assignment must be binary and propensity finite")
    if ((e < 0.0) | (e > 1.0)).any():
        raise ValueError("propensity must lie in [0, 1]")
    treated_weights = np.divide(1.0, e, out=np.zeros_like(e), where=(a == 1) & (e > 0))
    control_weights = np.divide(1.0, 1.0 - e, out=np.zeros_like(e), where=(a == 0) & (e < 1))
    treated_weights = treated_weights[a == 1]
    control_weights = control_weights[a == 0]
    return {
        "n": int(a.size),
        "observed_treatment_rate": float(a.mean()),
        "propensity_min": float(e.min()),
        "propensity_max": float(e.max()),
        "fraction_propensity_below_0_05": float(np.mean(e < PROPENSITY_EXTREME_THRESHOLD)),
        "fraction_propensity_above_0_95": float(np.mean(e > 1.0 - PROPENSITY_EXTREME_THRESHOLD)),
        "fraction_structural_zero_or_one": float(np.mean((e == 0.0) | (e == 1.0))),
        "treated_weight_ess": effective_sample_size(treated_weights),
        "control_weight_ess": effective_sample_size(control_weights),
        "treated_count": int(a.sum()),
        "control_count": int((1 - a).sum()),
    }


def protocol_manifest() -> dict:
    return {
        "protocol": PROTOCOL_ID,
        "version": PROTOCOL_VERSION,
        "status": STATUS,
        "confirmatory": False,
        "decision_grade": False,
        "candidate": "candidate_b_conditional_moments_frozen_at_gate2_v2",
        "gate2_acceptance_data_access": False,
        "blind_gate4_holdout_access": False,
        "root_seed": ROOT_SEED,
        "replicate_indices": [REPLICATE_START, REPLICATE_STOP - 1],
        "replicates_per_scenario": REPLICATE_STOP - REPLICATE_START,
        "seed_streams": {
            "calibration": CALIBRATION_STREAM,
            "generation": GENERATION_STREAM,
        },
        "scenario_count": len(SCENARIOS),
        "scenarios": [asdict(row) for row in SCENARIOS],
        "primary_diagnostics": [
            "assignment propensity support and extremes",
            "treated/control inverse-probability effective sample sizes",
            "true effect distribution and net-value distribution",
            "identification status and mechanism-specific limitations",
        ],
        "not_yet_specified_for_final_gate3": [
            "Candidate B inference-performance estimands and aggregation hierarchy",
            "precision-based replicate count for final evaluation",
            "coverage and false-action operating-characteristic thresholds",
            "multiplicity strategy across mechanism families and endpoints",
            "predeclared advance/no-advance rule",
        ],
        "evidence_boundary": (
            "Exploratory DGP characterization only; it is not Candidate B inference "
            "validation, independent confirmation, or evidence of real-customer causal validity."
        ),
        "holdout_provenance": (
            "All non-development scenarios are exposed stress-only cases. The four "
            "formerly locked scenarios are not a blind Gate 4 holdout."
        ),
    }


def validate_protocol() -> None:
    if len(SCENARIO_IDS) != len(set(SCENARIO_IDS)):
        raise ValueError("Gate 3 scenario IDs must be unique")
    if not SCENARIOS:
        raise ValueError("Gate 3 scenario matrix must not be empty")
    if REPLICATE_START < 0 or REPLICATE_STOP <= REPLICATE_START:
        raise ValueError("invalid Gate 3 replicate interval")
    for row in SCENARIOS:
        _identification_status(row.assignment_regime)


validate_protocol()

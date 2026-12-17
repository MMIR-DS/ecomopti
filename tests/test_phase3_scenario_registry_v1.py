"""Tests for the Phase 3 mechanism-family registry and holdout protocol."""
import numpy as np
import pandas as pd
import pytest

from ecomopti.phase3.research.scenario_registry_v1 import (
    PARTITIONS,
    SCENARIO_SPECS,
    get_scenarios,
    make_config,
    registry_manifest,
    validate_registry,
)
from ecomopti.phase3.research.simulator_v1 import generate_causal_dataset


def _features(n=2400):
    rng = np.random.default_rng(910)
    return pd.DataFrame({
        "x_risk": rng.normal(size=n),
        "x_value": rng.normal(size=n),
        "x_binary": rng.binomial(1, 0.4, size=n),
    })


def test_default_scenario_access_is_development_only():
    assert get_scenarios() == get_scenarios("development")
    with pytest.raises(ValueError, match="partition must be one of"):
        get_scenarios("all")


def test_registry_is_complete_unique_and_family_disjoint():
    validate_registry()
    assert len({spec.scenario_id for spec in SCENARIO_SPECS}) == len(SCENARIO_SPECS)
    assert {spec.partition for spec in SCENARIO_SPECS} == set(PARTITIONS)
    manifest = registry_manifest()
    assert manifest["counts"] == {
        "development": 6,
        "validation": 2,
        "locked_test": 4,
    }
    groups = manifest["mechanism_family_partition"]
    for left, right in (("development", "validation"), ("development", "locked_test"), ("validation", "locked_test")):
        assert set(groups[left]["assignment_families"]).isdisjoint(groups[right]["assignment_families"])
        assert set(groups[left]["effect_families"]).isdisjoint(groups[right]["effect_families"])


@pytest.mark.parametrize("partition", PARTITIONS)
def test_every_registered_scenario_generates_valid_data(partition):
    features = _features()
    for index, spec in enumerate(get_scenarios(partition)):
        config = make_config(spec, seed=1000 + index)
        result = generate_causal_dataset(features, config)
        factual, oracle = result["factual"], result["oracle"]
        assert len(factual) == len(oracle) == len(features)
        assert "true_p0" not in factual.columns
        assert "true_propensity" not in factual.columns
        assert np.isfinite(oracle["true_p0"]).all()
        assert np.isfinite(oracle["true_p1"]).all()
        np.testing.assert_allclose(
            oracle["true_effect_y1_minus_y0"], -oracle["true_delta_p"]
        )


def test_new_effect_families_have_distinct_shapes():
    features = _features()
    effects = {}
    for index, effect_regime in enumerate(
        ("sparse_benefit", "piecewise_benefit_harm", "nonlinear_interaction", "nonmonotone")
    ):
        spec = next(spec for spec in SCENARIO_SPECS if spec.effect_regime == effect_regime)
        result = generate_causal_dataset(
            features, make_config(spec, seed=2000 + index)
        )
        effects[effect_regime] = result["oracle"]["true_delta_p"].to_numpy()
    assert np.unique(effects["sparse_benefit"]).size == 2
    assert (effects["sparse_benefit"] >= 0.0).all()
    assert (effects["piecewise_benefit_harm"] > 0.0).any()
    assert (effects["piecewise_benefit_harm"] < 0.0).any()
    assert (effects["piecewise_benefit_harm"] == 0.0).any()
    assert np.ptp(effects["nonlinear_interaction"]) > 0.02
    assert np.ptp(effects["nonmonotone"]) > 0.02
    assert not np.allclose(
        effects["nonlinear_interaction"], effects["nonmonotone"]
    )


def test_make_config_rejects_unregistered_spec_and_unknown_overrides():
    spec = get_scenarios("development")[0]
    altered = type(spec)(
        scenario_id="not-registered",
        partition=spec.partition,
        assignment_regime=spec.assignment_regime,
        assignment_family=spec.assignment_family,
        effect_regime=spec.effect_regime,
        effect_family=spec.effect_family,
        purpose=spec.purpose,
    )
    with pytest.raises(ValueError, match="exact registered"):
        make_config(altered, seed=1)
    with pytest.raises(ValueError, match="overrides"):
        make_config(spec, seed=1, hidden_truth=True)


def test_registry_manifest_explicitly_blocks_confirmatory_claims():
    manifest = registry_manifest()
    assert manifest["protocol_status"] == "predeclared_structure_seed_precision_and_acceptance_gates_pending"
    assert any("precision-based" in item for item in manifest["unresolved_before_confirmatory_evaluation"])
    assert "no real-customer causal validity" in manifest["evidence_boundary"].lower()

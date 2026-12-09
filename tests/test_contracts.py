"""Tests for the shared scientific contracts."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecomopti.contracts import (
    DGPManifest,
    FeatureContract,
    derive_churn_estimands,
    sample_binary_treatment,
    validate_customer_ids,
    validate_propensity,
)


def _manifest(**overrides):
    values = dict(
        seed=17,
        feature_names=("tenure", "MonthlyCharges", "Contract_Two year"),
        assignment_model="logistic",
        assignment_parameters={"intercept": -0.8, "tenure": 0.02},
        baseline_risk_model="logistic",
        baseline_risk_parameters={"intercept": -1.2, "tenure": -0.01},
        relative_reduction_model="bounded_linear",
        relative_reduction_parameters={"base": 0.08, "tenure": 0.001},
        value_at_risk_model="fixed_formula",
        value_at_risk_parameters={"base": 100.0, "monthly_charge_weight": 2.0},
        treatment_cost=5.0,
    )
    values.update(overrides)
    return DGPManifest(**values)


def test_positive_relative_reduction_has_negative_churn_cate():
    result = derive_churn_estimands([0.2, 0.4], [0.1, 0.25])
    np.testing.assert_allclose(result.p1, [0.18, 0.30])
    np.testing.assert_allclose(result.churn_cate, [-0.02, -0.10])
    np.testing.assert_allclose(result.absolute_churn_reduction, [0.02, 0.10])
    np.testing.assert_allclose(result.relative_churn_reduction, [0.1, 0.25])


def test_negative_relative_reduction_means_treatment_harms_churn_risk():
    result = derive_churn_estimands([0.2], [-0.1])
    assert result.p1[0] == pytest.approx(0.22)
    assert result.churn_cate[0] > 0
    assert result.absolute_churn_reduction[0] < 0


@pytest.mark.parametrize(
    "p0, relative",
    [
        ([1.2], [0.1]),
        ([0.0], [0.1]),
        ([0.2], [2.0]),
        ([0.2, 0.3], [0.1]),
        ([float("nan")], [0.1]),
    ],
)
def test_invalid_estimand_inputs_fail_loudly(p0, relative):
    with pytest.raises(ValueError):
        derive_churn_estimands(p0, relative)


def test_propensity_validation_does_not_clip_invalid_values():
    with pytest.raises(ValueError, match="clipping"):
        validate_propensity([0.02, 0.5, 0.98])


def test_bernoulli_assignment_is_reproducible_and_not_a_fixed_quota():
    propensity = np.linspace(0.15, 0.75, 20_000)
    first = sample_binary_treatment(propensity, seed=2026)
    second = sample_binary_treatment(propensity, seed=2026)
    np.testing.assert_array_equal(first, second)
    assert set(np.unique(first)).issubset({0, 1})
    # Independent Bernoulli draws fluctuate around the expected count; they
    # are not forced to an exact top-k treatment quota.
    expected = propensity.sum()
    # With this fixed seed, the Bernoulli draw must not collapse to the exact
    # rounded expected quota (which a top-k assignment would enforce).
    assert first.sum() != round(expected)
    assert abs(first.sum() - expected) < 6 * np.sqrt(np.sum(propensity * (1 - propensity)))


def test_feature_contract_requires_exact_order_and_blocks_oracle_columns():
    contract = FeatureContract(("tenure", "MonthlyCharges"))
    assert contract.validate(["tenure", "MonthlyCharges"]) == (
        "tenure",
        "MonthlyCharges",
    )
    with pytest.raises(ValueError, match="feature contract mismatch"):
        contract.validate(["MonthlyCharges", "tenure"])
    with pytest.raises(ValueError, match="forbidden"):
        FeatureContract(("tenure", "true_uplift"))


def test_customer_ids_must_be_unique_and_exactly_aligned():
    assert validate_customer_ids(["C1", "C2"], ["C1", "C2"]) == ("C1", "C2")
    with pytest.raises(ValueError, match="unique"):
        validate_customer_ids(["C1", "C1"])
    with pytest.raises(ValueError, match="alignment"):
        validate_customer_ids(["C2", "C1"], ["C1", "C2"])


def test_dgp_manifest_is_stable_and_split_invariant():
    first = _manifest()
    second = _manifest()
    assert first.to_dict() == second.to_dict()
    assert first.fingerprint() == second.fingerprint()
    assert len(first.fingerprint()) == 64


def test_dgp_manifest_rejects_oracle_features_and_real_currency_units():
    with pytest.raises(ValueError, match="oracle"):
        _manifest(feature_names=("tenure", "true_cate"))
    with pytest.raises(ValueError, match="synthetic_value_unit"):
        _manifest(value_unit="USD")


def test_dgp_manifest_rejects_split_specific_parameterization():
    with pytest.raises(ValueError, match="shared_dgp_parameters"):
        _manifest(split_policy="fit_per_split")


@pytest.mark.parametrize("missing_id", [None, float("nan"), "", "  ", "NaN", "<NA>"])
def test_customer_ids_reject_null_and_missing_values(missing_id):
    with pytest.raises(ValueError, match="null|missing|empty"):
        validate_customer_ids(["C1", missing_id])


def test_feature_contract_and_dgp_reject_survival_outcomes():
    for outcome_column in ("E", "T"):
        with pytest.raises(ValueError, match="forbidden"):
            FeatureContract(("tenure", outcome_column))
        with pytest.raises(ValueError, match="oracle"):
            _manifest(feature_names=("tenure", outcome_column))

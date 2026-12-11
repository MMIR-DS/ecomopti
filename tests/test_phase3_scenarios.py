"""Contract tests for the versioned Phase 3 response-scenario layer."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from ecomopti.phase3.research.scenarios import (
    SCENARIOS,
    generate_scenario_splits,
)


def _base_splits(n=360):
    result = {}
    for split_index, name in enumerate(("train", "val", "test")):
        rng = np.random.default_rng(100 + split_index)
        tenure = rng.uniform(1.0, 72.0, n)
        charges = rng.uniform(20.0, 120.0, n)
        monthly = rng.binomial(1, 0.45, n)
        p0 = 0.08 + 0.20 / (1.0 + np.exp(-(
            -0.8 + 0.018 * (charges - 70.0) - 0.012 * (tenure - 36.0)
        )))
        propensity = 0.15 + 0.55 / (1.0 + np.exp(-(
            -0.3 + 0.012 * (charges - 70.0) + 0.01 * (36.0 - tenure)
        )))
        result[name] = pd.DataFrame({
            "customerID": [f"{name}-{i}" for i in range(n)],
            "tenure": tenure,
            "MonthlyCharges": charges,
            "Contract_Month-to-month": monthly,
            "true_propensity": propensity,
            "true_p0": p0,
            "synthetic_value_at_risk": charges * 1.8,
            "synthetic_treatment_cost": np.full(n, 0.5),
        })
    return result


def test_exact_null_has_zero_effect_and_preserves_p0(tmp_path):
    base = _base_splits()
    generated = generate_scenario_splits(
        base, tmp_path / "exact-null", scenario="exact_null", random_seed=17
    )
    for name, frame in generated["splits"].items():
        assert np.all(frame["true_delta_p"].to_numpy() == 0.0)
        np.testing.assert_allclose(frame["true_p1"], frame["true_p0"])
        assert np.all(frame["true_incremental_net_value"].to_numpy() == -0.5)
        assert set(frame["A"].unique()).issubset({0, 1})
        assert set(frame["Y"].unique()).issubset({0, 1})


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_all_scenarios_produce_valid_probability_truth(scenario, tmp_path):
    generated = generate_scenario_splits(
        _base_splits(), tmp_path / scenario, scenario=scenario, random_seed=23
    )
    for frame in generated["splits"].values():
        assert np.isfinite(frame["true_p1"]).all()
        assert frame["true_p1"].between(0.0, 1.0).all()
        np.testing.assert_allclose(
            frame["true_effect_y1_minus_y0"], -frame["true_delta_p"]
        )
        assert np.isfinite(frame["true_incremental_net_value"]).all()


def test_scenario_streams_are_reproducible_and_seed_sensitive(tmp_path):
    base = _base_splits()
    first = generate_scenario_splits(
        base, tmp_path / "first", scenario="mixed_benefit_harm", random_seed=99
    )
    repeated = generate_scenario_splits(
        base, tmp_path / "repeat", scenario="mixed_benefit_harm", random_seed=99
    )
    changed = generate_scenario_splits(
        base, tmp_path / "changed", scenario="mixed_benefit_harm", random_seed=100
    )
    for name in ("train", "val", "test"):
        pd.testing.assert_frame_equal(first["splits"][name], repeated["splits"][name])
    assert not np.array_equal(
        first["splits"]["train"]["A"].to_numpy(),
        changed["splits"]["train"]["A"].to_numpy(),
    )


def test_mixed_effect_scenario_contains_benefit_and_harm(tmp_path):
    generated = generate_scenario_splits(
        _base_splits(), tmp_path, scenario="mixed_benefit_harm",
        random_seed=8, effect_amplitude=0.02,
    )
    delta = generated["splits"]["train"]["true_delta_p"].to_numpy()
    assert (delta > 0).any()
    assert (delta < 0).any()


def test_manifest_hashes_and_feature_boundary_are_explicit(tmp_path):
    base = _base_splits()
    output = tmp_path / "scenario"
    generated = generate_scenario_splits(
        base, output, scenario="risk_orthogonal", random_seed=31
    )
    manifest = json.loads((output / "manifest.json").read_text())
    for name in ("train", "val", "test"):
        expected = hashlib.sha256(
            (output / f"{name}_uplift.csv").read_bytes()
        ).hexdigest()
        assert manifest["output_files_sha256"][f"{name}_uplift.csv"] == expected
    forbidden = set(manifest["truth_columns_excluded_from_features"])
    assert {"true_p0", "true_p1", "true_delta_p", "true_propensity", "A", "Y"} <= forbidden
    assert "customerID" not in manifest["source_feature_names"]
    assert manifest["scenario"] == "risk_orthogonal"
    assert "not statistical independence" in manifest["limitations"][1]


def test_risk_orthogonal_effect_has_zero_train_linear_covariance(tmp_path):
    generated = generate_scenario_splits(
        _base_splits(), tmp_path, scenario="risk_orthogonal", random_seed=2
    )
    frame = generated["splits"]["train"]
    covariance = np.cov(
        frame["true_p0"].to_numpy(), frame["true_delta_p"].to_numpy(), ddof=0
    )[0, 1]
    assert abs(covariance) < 1e-10
    assert (frame["true_delta_p"] > 0).any()
    assert (frame["true_delta_p"] < 0).any()
    # Zero linear covariance is not a claim of statistical independence.

def test_parameter_seed_and_assignment_seed_are_independent(tmp_path):
    base = _base_splits()
    first = generate_scenario_splits(
        base, tmp_path / "first", scenario="smooth_heterogeneous",
        random_seed=101, parameter_seed=7,
    )
    assignment_changed = generate_scenario_splits(
        base, tmp_path / "assignment-changed", scenario="smooth_heterogeneous",
        random_seed=102, parameter_seed=7,
    )
    parameters_changed = generate_scenario_splits(
        base, tmp_path / "parameters-changed", scenario="smooth_heterogeneous",
        random_seed=101, parameter_seed=8,
    )
    for split_name in ("train", "val", "test"):
        first_frame = first["splits"][split_name]
        assignment_frame = assignment_changed["splits"][split_name]
        parameter_frame = parameters_changed["splits"][split_name]
        np.testing.assert_allclose(first_frame["true_delta_p"], assignment_frame["true_delta_p"])
        np.testing.assert_array_equal(first_frame["A"], parameter_frame["A"])
        assert not np.allclose(first_frame["true_delta_p"], parameter_frame["true_delta_p"])
        assert not np.array_equal(first_frame["A"], assignment_frame["A"])


def test_default_parameter_seed_preserves_nominal_score_coefficients(tmp_path):
    generated = generate_scenario_splits(
        _base_splits(), tmp_path, scenario="smooth_heterogeneous",
        random_seed=1,
    )
    assert generated["manifest"]["parameter_seed"] is None
    assert generated["manifest"]["score_parameters"][
        "feature_score_coefficients_tenure_charge_monthly"
    ] == [0.65, -0.45, 0.25]

def test_invalid_scenario_inputs_and_overlapping_ids_are_rejected(tmp_path):
    base = _base_splits()
    with pytest.raises(ValueError, match="scenario"):
        generate_scenario_splits(base, tmp_path, scenario="oracle_uplift", random_seed=1)
    with pytest.raises(ValueError, match="effect_amplitude"):
        generate_scenario_splits(
            base, tmp_path, scenario="constant_benefit",
            random_seed=1, effect_amplitude=0.5,
        )
    overlapping = {name: frame.copy() for name, frame in base.items()}
    overlapping["val"].loc[0, "customerID"] = overlapping["train"].loc[0, "customerID"]
    with pytest.raises(ValueError, match="overlaps"):
        generate_scenario_splits(
            overlapping, tmp_path, scenario="exact_null", random_seed=1
        )


def test_invalid_potential_outcome_probability_is_not_silently_clipped(tmp_path):
    base = _base_splits()
    base["train"]["true_p0"] = 0.06
    base["val"]["true_p0"] = 0.06
    base["test"]["true_p0"] = 0.06
    with pytest.raises(ValueError, match="invalid p1"):
        generate_scenario_splits(
            base, tmp_path, scenario="constant_benefit",
            random_seed=1, effect_amplitude=0.10,
        )

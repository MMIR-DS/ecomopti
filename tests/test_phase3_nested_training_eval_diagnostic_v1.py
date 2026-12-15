import numpy as np
import pandas as pd

from ecomopti.phase3.research.nested_training_eval_diagnostic_v1 import (
    _validate_covariates,
    derive_nested_seed,
    summarize_error_decomposition,
)


def test_full_nested_seed_grid_is_reproducible_unique_and_separate_from_training():
    # Exercise every seed used by the 24,000-draw diagnostic, not a small sample.
    coordinates = [
        (20261215, scenario, training, evaluation, 1)
        for scenario in range(6)
        for training in range(550, 570)
        for evaluation in range(200)
    ]
    seeds = [derive_nested_seed(*coordinate) for coordinate in coordinates]
    assert seeds == [derive_nested_seed(*coordinate) for coordinate in coordinates]
    assert len(seeds) == 6 * 20 * 200
    assert len(seeds) == len(set(seeds))
    assert all(0 <= value < 2**64 for value in seeds)

    # Existing training/calibration/nuisance/learner streams use the legacy
    # 32-bit derivation. Check that the evaluation namespace does not overlap.
    from ecomopti.phase3.research.abstention_policy_v1 import _derive_seed

    training_seeds = {
        _derive_seed(20261215, scenario, training, stream)
        for scenario in range(6)
        for training in range(550, 570)
        for stream in (0, 2, 3, 100, 101, 102, 103, 104)
    }
    assert len(training_seeds) == 6 * 20 * 8
    assert not training_seeds.intersection(seeds)


def test_error_mse_decomposition_identity():
    errors = np.array([
        [-0.2, 0.1, 0.0, 0.3],
        [0.1, 0.2, -0.1, 0.0],
        [0.4, 0.2, 0.3, 0.1],
    ])
    result = summarize_error_decomposition(errors)
    assert np.isclose(
        result["decomposed_total_error_mse"],
        result["empirical_total_error_mse"],
    )
    assert result["decomposition_identity_absolute_error"] < 1e-12


def test_covariate_contract_drops_historical_outcome_metadata():
    frame = pd.DataFrame({
        "customerID": ["a", "b", "c"],
        "E": [0, 1, 0],
        "T": [2, 5, 7],
        "MonthlyCharges": [20.0, 30.0, 40.0],
        "Contract_Month": [1.0, 0.0, 1.0],
    })
    covariates, features = _validate_covariates(frame, "customerID")
    assert list(covariates.columns) == [
        "customerID", "MonthlyCharges", "Contract_Month"
    ]
    assert features == ["MonthlyCharges", "Contract_Month"]


def test_error_decomposition_reports_finite_evaluation_sample_correction():
    errors = np.array([
        [0.0, 1.0, 2.0],
        [1.0, 2.0, 3.0],
        [3.0, 4.0, 5.0],
    ])
    result = summarize_error_decomposition(errors)
    expected_within = float(errors.var(axis=1, ddof=0).mean())
    expected_correction = expected_within / errors.shape[1]
    expected_raw_between = float(errors.mean(axis=1).var(ddof=0))
    expected_corrected_between = float(errors.mean(axis=1).var(ddof=1) - expected_correction)
    assert np.isclose(result["mean_within_training_evaluation_error_variance"], expected_within)
    assert np.isclose(result["finite_evaluation_sample_correction"], expected_correction)
    assert np.isclose(
        result["raw_descriptive_between_training_conditional_bias_variance"],
        expected_raw_between,
    )
    assert np.isclose(
        result["finite_evaluation_sample_corrected_between_training_conditional_bias_variance"],
        expected_corrected_between,
    )

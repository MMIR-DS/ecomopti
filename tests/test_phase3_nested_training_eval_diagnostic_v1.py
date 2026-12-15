import numpy as np
import pandas as pd

from ecomopti.phase3.research.nested_training_eval_diagnostic_v1 import (
    _validate_covariates,
    derive_nested_seed,
    summarize_error_decomposition,
)


def test_nested_seed_coordinates_are_reproducible_and_distinct():
    coordinates = [
        (20261215, scenario, training, evaluation, 1)
        for scenario in range(6)
        for training in range(550, 553)
        for evaluation in range(5)
    ]
    seeds = [
        derive_nested_seed(*coordinate)
        for coordinate in coordinates
    ]
    assert seeds == [
        derive_nested_seed(*coordinate)
        for coordinate in coordinates
    ]
    assert len(seeds) == len(set(seeds))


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

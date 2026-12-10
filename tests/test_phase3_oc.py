from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecomopti.phase3.benchmark_oc import (
    EFFECT_LEVELS, FAMILIES, FAMILY_EFFECT_LEVELS, _apply_effects, _evaluate_context, _family_effects,
    _resample_population, _select_positive, _selected_effect_shares,
)
from ecomopti.phase3.dgp_v2 import generate_v2_splits


def _source_splits(seed=13):
    rng = np.random.default_rng(seed)
    result = {}
    for name, n in (("train", 1200), ("val", 400), ("test", 400)):
        tenure = rng.integers(1, 73, n).astype(float)
        charges = rng.uniform(20, 120, n)
        monthly = (rng.random(n) < 0.55).astype(float)
        logits = -1.6 - 0.012 * tenure + 0.014 * charges + 0.35 * monthly
        event = rng.binomial(1, 1 / (1 + np.exp(-logits)))
        result[name] = pd.DataFrame({
            "customerID": [f"{name}-{i}" for i in range(n)],
            "E": event, "T": tenure, "tenure": tenure,
            "MonthlyCharges": charges,
            "Contract_Month-to-month": monthly,
            "SeniorCitizen": rng.integers(0, 2, n).astype(float),
        })
    return result


@pytest.fixture()
def base(tmp_path):
    source = _source_splits()
    return generate_v2_splits(
        source, tmp_path / "base", seed=101, baseline_target=0.18,
        assignment_rate=0.35, harmful_fraction=0.35,
    )["splits"]


def test_telco_population_bootstrap_preserves_split_sizes_and_unique_row_ids():
    sampled = _resample_population(_source_splits(), 99, 4)
    for name, n in (("train", 1200), ("val", 400), ("test", 400)):
        assert len(sampled[name]) == n
        assert sampled[name]["customerID"].is_unique
        assert sampled[name]["customerID"].str.startswith(f"pop4-{name}-").all()


@pytest.mark.parametrize("family", FAMILIES)
def test_all_families_generate_finite_valid_potential_outcomes(base, family):
    effects, _ = _family_effects(base, family, 0.005, 444)
    generated = _apply_effects(base, effects, 555, 666)
    for split in ("train", "val", "test"):
        frame = generated[split]
        np.testing.assert_allclose(frame["true_delta_p"], frame["true_p0"] - frame["true_p1"])
        np.testing.assert_allclose(frame["true_effect_y1_minus_y0"], -frame["true_delta_p"])
        assert frame["true_p1"].between(0, 1).all()
        assert frame["true_propensity"].between(0, 1, inclusive="neither").all()
        assert set(frame["A"].unique()).issubset({0, 1})
        assert set(frame["Y"].unique()).issubset({0, 1})


def test_null_family_has_exact_zero_conditional_effect(base):
    effects, _ = _family_effects(base, "null_effect", 0.005, 1)
    for values in effects.values():
        assert np.array_equal(values, np.zeros_like(values))


def test_constant_family_has_exact_requested_mean(base):
    effects, _ = _family_effects(base, "constant", 0.005, 2)
    for values in effects.values():
        np.testing.assert_allclose(values, 0.005)


def test_heldout_mechanism_shift_reverses_test_response(base):
    effects, _ = _family_effects(base, "heldout_mechanism_shift", 0.005, 3)
    assert effects["train"].mean() > 0
    assert effects["val"].mean() > 0
    assert effects["test"].mean() < 0


def test_response_and_assignment_outcome_seeds_are_separate(base):
    effects, _ = _family_effects(base, "risk_independent", 0.005, 7)
    first = _apply_effects(base, effects, 100, 200)
    second = _apply_effects(base, effects, 101, 201)
    for split in ("train", "val", "test"):
        np.testing.assert_array_equal(first[split]["true_delta_p"], second[split]["true_delta_p"])
        assert not np.array_equal(first[split]["A"], second[split]["A"])
        assert not np.array_equal(first[split]["Y"], second[split]["Y"])


def test_positive_policy_respects_capacity_and_never_selects_nonpositive():
    score = np.array([0.5, -1.0, 0.2, 0.1, -0.3, 0.4])
    selected = _select_positive(score, 0.5)
    assert selected.sum() <= 3
    assert (score[selected] > 0).all()
    assert not _select_positive(np.array([-1.0, 0.0]), 0.5).any()


def test_effect_grid_contains_null_practical_candidates_and_adverse_case():
    assert "null_effect" in FAMILIES
    assert 0.0 in EFFECT_LEVELS
    assert any(x < 0 for x in EFFECT_LEVELS)
    assert any(x > 0 for x in EFFECT_LEVELS)
    assert max(FAMILY_EFFECT_LEVELS["sparse_nonlinear"]) == 0.01
    assert max(FAMILY_EFFECT_LEVELS["constant"]) == 0.02


def test_expanded_family_effect_grid_keeps_all_potential_outcomes_feasible(base):
    for family, levels in FAMILY_EFFECT_LEVELS.items():
        for index, effect in enumerate(levels):
            effects, _ = _family_effects(base, family, effect, 700 + index)
            generated = _apply_effects(base, effects, 800 + index, 900 + index)
            for split in ("train", "val", "test"):
                assert generated[split]["true_p1"].between(0.0, 1.0).all()



def test_selected_effect_shares_distinguish_adverse_from_zero_effect():
    shares = _selected_effect_shares(
        np.array([-0.01, 0.0, 0.02, 0.0]),
        np.array([True, True, True, True]),
    )
    assert shares["adverse_share"] == pytest.approx(0.25)
    assert shares["nonbenefit_share"] == pytest.approx(0.75)
    assert shares["zero_effect_share"] == pytest.approx(0.50)


def test_selected_effect_shares_are_zero_for_no_action():
    shares = _selected_effect_shares(
        np.array([-0.01, 0.0, 0.02]),
        np.array([False, False, False]),
    )
    assert shares == {
        "adverse_share": 0.0,
        "nonbenefit_share": 0.0,
        "zero_effect_share": 0.0,
    }



def test_context_evaluation_reports_point_and_lcb_selection_diagnostics(base):
    effects, _ = _family_effects(base, "null_effect", 0.0, 44)
    generated = _apply_effects(base, effects, 55, 66)
    result = _evaluate_context(generated, 0.5, 77)
    assert result["selected_model"] in {"hgb_s", "interaction_logistic", "no_action"}
    assert result["selected_model_lcb"] in {"hgb_s", "interaction_logistic", "no_action"}
    assert "validation_best_candidate_lcb_per_1000" in result
    assert "test_policy_value_lcb_per_1000" in result
    assert "test_selected_adverse_share" in result
    assert "test_selected_nonbenefit_share" in result
    assert "test_selected_mean_effect_pp" in result
    assert "test_selected_gross_benefit_per_1000" in result
    assert "test_selected_cost_per_1000" in result
    if result["selected_model"] == "no_action":
        assert result["validation_dr_value_per_1000"] == 0.0
        assert result["test_policy_value_per_1000"] == 0.0

"""Artifact-independent causal DGP, feature-contract, estimator and policy tests."""
import json
import numpy as np
import pandas as pd
import pytest

from ecomopti.phase3.generate_semi_synthetic import build_dgp_components, generate_split
from ecomopti.phase3.metrics_uplift import evaluate_cate_and_policy
from ecomopti.phase3.train_uplift import cross_fitted_dr_pseudo_outcome


def _frame(n=800):
    rng = np.random.default_rng(7)
    return pd.DataFrame({
        "customerID": ["cust-{}".format(i) for i in range(n)],
        "tenure": rng.integers(0, 72, n),
        "MonthlyCharges": rng.uniform(20, 120, n),
        "Contract_Month-to-month": (rng.random(n) < .45).astype(int),
        "OnlineSecurity_No": (rng.random(n) < .35).astype(int),
        "feature_extra": rng.normal(size=n),
        "E": rng.integers(0, 2, n),
        "T": rng.integers(1, 72, n),
    })


def test_dgp_truth_is_deterministic_split_invariant_and_algebraically_consistent():
    frame = _frame()
    one, two = build_dgp_components(frame), build_dgp_components(frame.copy())
    for key in ("true_propensity", "p0_churn", "p1_churn", "tau_cate_churn"):
        np.testing.assert_allclose(one[key], two[key], atol=0, rtol=0)
    np.testing.assert_allclose(one["tau_cate_churn"], one["p1_churn"] - one["p0_churn"])
    np.testing.assert_allclose(one["absolute_churn_reduction"], one["p0_churn"] - one["p1_churn"])
    assert one["true_propensity"].min() >= .20
    assert one["true_propensity"].max() <= .80
    assert (one["p1_churn"] <= one["p0_churn"]).all()
    # Baseline-risk ranking must not trivially reproduce the treatment-effect oracle.
    k = int(np.ceil(len(frame) * .20))
    risk_only = np.argsort(-one["p0_churn"])[:k]
    oracle = np.argsort(one["tau_cate_churn"])[:k]
    assert not np.array_equal(risk_only, oracle)


def test_mixed_response_scenario_has_beneficial_null_and_harmful_subgroups():
    frame = _frame(2000)
    dgp = build_dgp_components(frame, response_scenario="mixed")
    security = frame["OnlineSecurity_No"].to_numpy(bool)
    monthly = frame["Contract_Month-to-month"].to_numpy(bool)
    beneficial = (~security) & (~monthly)
    harmful = security & monthly
    neutral = ~(beneficial | harmful)
    assert beneficial.any() and neutral.any() and harmful.any()
    assert (dgp["tau_cate_churn"][beneficial] < 0).all()
    assert (dgp["tau_cate_churn"][neutral] == 0).all()
    assert (dgp["tau_cate_churn"][harmful] > 0).all()
    assert (dgp["p1_churn"] >= 0).all() and (dgp["p1_churn"] <= 1).all()
    with pytest.raises(ValueError, match="Unknown response scenario"):
        build_dgp_components(frame, response_scenario="unknown")


def test_assignment_is_bernoulli_not_fixed_quota_and_reproducible_by_seed():
    frame = _frame(5000)
    first = generate_split(frame, "train", 42)
    repeat = generate_split(frame, "train", 42)
    other = generate_split(frame, "train", 43)
    np.testing.assert_array_equal(first["A"], repeat["A"])
    np.testing.assert_array_equal(first["Y"], repeat["Y"])
    assert not np.array_equal(first["A"], other["A"])
    assert first["A"].sum() != int(len(first) * .5)
    assert abs(first["A"].mean() - first["true_propensity"].mean()) < .04
    assert "T" not in first and "E" not in first


def test_truth_and_post_treatment_columns_are_excluded_from_model_features():
    from ecomopti.phase3.config import META_COLUMNS
    generated = generate_split(_frame(), "train", 42)
    features = [name for name in generated.columns if name not in META_COLUMNS]
    assert features
    assert not set(features).intersection({
        "customerID", "A", "Y", "E", "T", "p0_churn", "p1_churn",
        "tau_cate_churn", "absolute_churn_reduction", "true_propensity",
    })


def test_loader_enforces_ordered_contract_and_rejects_truth_leakage(tmp_path, monkeypatch):
    import ecomopti.phase3.loader as loader
    from ecomopti.phase3.config import DGP_VERSION
    monkeypatch.setattr(loader, "PROCESSED_DIR", tmp_path)
    contract = {"dgp_version": DGP_VERSION, "features": ["x2", "x1"]}
    (tmp_path / "feature_contract.json").write_text(json.dumps(contract))
    frame = pd.DataFrame({
        "x1": [1., 2.], "x2": [3., 4.], "A": [0, 1], "Y": [0, 1],
        "true_propensity": [.4, .6], "p0_churn": [.2, .2], "p1_churn": [.18, .18],
        "tau_cate_churn": [-.02, -.02], "absolute_churn_reduction": [.02, .02],
        "dgp_version": [DGP_VERSION, DGP_VERSION],
    })
    frame.to_csv(tmp_path / "train_uplift.csv", index=False)
    loaded = loader.load_processed_split("train")
    np.testing.assert_array_equal(loaded["X"], [[3., 1.], [4., 2.]])
    contract["features"] = ["x1", "true_propensity"]
    (tmp_path / "feature_contract.json").write_text(json.dumps(contract))
    with pytest.raises(ValueError, match="truth leakage"):
        loader.load_feature_contract()


def test_dr_pseudo_outcome_is_finite_and_diagnostics_keep_raw_propensity():
    rng = np.random.default_rng(9)
    X = rng.normal(size=(600, 4))
    e = .2 + .6 / (1 + np.exp(-.3 * X[:, 0]))
    A = rng.binomial(1, e)
    p0 = .18 + .02 / (1 + np.exp(-X[:, 1]))
    p1 = p0 - .04 - .02 / (1 + np.exp(-X[:, 0]))
    Y = rng.binomial(1, np.where(A == 1, p1, p0))
    pseudo, diagnostics = cross_fitted_dr_pseudo_outcome(X, A, Y, n_splits=3, random_state=11)
    assert np.isfinite(pseudo).all()
    assert 0 <= diagnostics["raw_propensity_min"] <= 1
    assert 0 <= diagnostics["raw_propensity_max"] <= 1
    assert diagnostics["estimator_truncation"] == [.05, .95]


def test_policy_evaluation_selects_most_negative_churn_cate():
    p0 = np.full(4, .20)
    tau = np.array([-.10, -.05, -.01, 0.])
    result = evaluate_cate_and_policy(tau, p0, p0 + tau, target_fraction=.25,
                                      random_repeats=50, random_state=3)
    assert result["model_expected_churn_rate"] == pytest.approx(.175)
    assert result["oracle_expected_churn_rate"] == pytest.approx(.175)
    assert result["risk_only_expected_churn_rate"] == pytest.approx(.19)
    assert result["policy_regret_vs_oracle"] == pytest.approx(0.)
    assert result["model_churn_reduction_vs_no_treatment"] > 0


def test_policy_metric_rejects_misaligned_or_invalid_probabilities():
    with pytest.raises(ValueError, match="aligned"):
        evaluate_cate_and_policy(np.array([0.]), np.array([.2, .3]), np.array([.1, .2]))
    with pytest.raises(ValueError, match="probabilities"):
        evaluate_cate_and_policy(np.array([0.]), np.array([1.2]), np.array([.2]))


def test_phase4_loader_fails_closed_for_causal_dgp_v2(tmp_path, monkeypatch):
    from ecomopti.phase4 import loader as phase4_loader
    processed = tmp_path / "processed"
    processed.mkdir()
    pd.DataFrame({"dgp_version": ["causal_dgp_v2"]}).to_csv(
        processed / "test_uplift.csv", index=False
    )
    monkeypatch.setattr(phase4_loader, "PHASE3_ARTIFACTS_DIR", tmp_path)
    with pytest.raises(phase4_loader.DataLoadingError, match="Stage D"):
        phase4_loader.load_phase3_uplift_with_base_churn("test", "dr_learner")

def test_policy_metrics_are_invariant_to_row_order_when_scores_have_cutoff_ties():
    p0 = np.array([.30, .30, .10, .10, .20, .20])
    tau = np.array([-.08, -.08, -.01, -.01, -.04, -.04])
    pred = np.array([-.07, -.07, -.02, -.02, -.03, -.03])
    baseline = evaluate_cate_and_policy(pred, p0, p0 + tau, target_fraction=.5,
                                        random_repeats=40, random_state=21)
    perm = np.array([5, 2, 0, 4, 1, 3])
    shuffled = evaluate_cate_and_policy(pred[perm], p0[perm], (p0 + tau)[perm],
                                        target_fraction=.5, random_repeats=40, random_state=21)
    for key in ("model_expected_churn_rate", "risk_only_expected_churn_rate",
                "oracle_expected_churn_rate", "model_policy_regret_vs_risk_only"):
        assert baseline[key] == pytest.approx(shuffled[key])
    assert baseline["policy_tie_method"].startswith("fractional inclusion")

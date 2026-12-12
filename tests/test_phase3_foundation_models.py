"""Contract tests for the optional CausalPFN adapter (no model download)."""
import numpy as np
import pytest

from ecomopti.phase3.research.foundation import CausalPFNAdapter


class FakeCATEEstimator:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def fit(self, X, treatment, outcome):
        self.X = X
        self.treatment = treatment
        self.outcome = outcome
        return self

    def estimate_cate(self, X):
        return np.full(len(X), -0.12, dtype=np.float32)


def _data(n=240, seed=23):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    A = np.tile([0, 1], n // 2)
    rng.shuffle(A)
    Y = rng.binomial(1, 0.25, size=n)
    return X, A, Y


def test_causalpfn_adapter_uses_native_api_and_preserves_effect_sign():
    X, A, Y = _data()
    adapter = CausalPFNAdapter(estimator_factory=FakeCATEEstimator).fit(X, A, Y)
    effect = adapter.effect(X[:17])

    assert effect.shape == (17,)
    assert np.isfinite(effect).all()
    assert np.all(effect < 0)
    assert adapter.diagnostics_["model"] == "CausalPFN"
    assert adapter.diagnostics_["n_control"] + adapter.diagnostics_["n_treated"] == len(X)
    assert adapter.estimator_.X.dtype == np.float32
    assert adapter.estimator_.treatment.dtype == np.float32
    assert adapter.estimator_.outcome.dtype == np.float32
    assert adapter.estimator_.kwargs["device"] == "cpu"


def test_causalpfn_adapter_supports_prediction_alias_and_rejects_bad_state():
    X, A, Y = _data()
    adapter = CausalPFNAdapter(estimator_factory=FakeCATEEstimator)
    with pytest.raises(RuntimeError, match="fit"):
        adapter.effect(X)
    adapter.fit(X, A, Y)
    np.testing.assert_allclose(adapter.predict_effect(X[:3]), [-0.12] * 3)
    with pytest.raises(ValueError, match="feature count"):
        adapter.effect(X[:, :2])


def test_causalpfn_adapter_rejects_invalid_training_and_configuration():
    X, A, Y = _data()
    with pytest.raises(ValueError, match="aligned"):
        CausalPFNAdapter(estimator_factory=FakeCATEEstimator).fit(X, A[:-1], Y)
    with pytest.raises(ValueError, match="at least 10"):
        CausalPFNAdapter(estimator_factory=FakeCATEEstimator).fit(X[:20], np.r_[np.zeros(19), 1], Y[:20])
    with pytest.raises(ValueError, match="positive"):
        CausalPFNAdapter(max_query_length=0)

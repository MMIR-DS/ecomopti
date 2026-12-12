"""Optional CausalPFN adapter for the Phase 3 research benchmark.

CausalPFN estimates tau(x) = E[Y(1) - Y(0) | X=x]. For EcomOpti's
binary churn outcome (Y=1 means churn), negative effects indicate benefit.
The dependency is imported lazily so the core package remains lightweight.
"""
from __future__ import annotations

import importlib.util
from typing import Callable

import numpy as np

from .estimators import _validate_prediction_data, _validate_training_data


class CausalPFNAdapter:
    """CausalPFN with the same fit/effect interface as EcomOpti's meta-learners.

    Install the optional dependency with pip install -e ".[phase3-causal]".
    The first fit may download pretrained weights from Hugging Face.
    """

    def __init__(
        self,
        device: str | None = None,
        model_path: str = "vdblm/causalpfn",
        max_context_length: int = 4096,
        max_query_length: int = 4096,
        num_neighbours: int = 1024,
        verbose: bool = False,
        cache_dir: str | None = None,
        estimator_factory: Callable | None = None,
    ):
        if max_context_length < 2 or max_query_length < 1 or num_neighbours < 1:
            raise ValueError("context length, query length, and neighbour count must be positive.")
        self.device = device
        self.model_path = model_path
        self.max_context_length = int(max_context_length)
        self.max_query_length = int(max_query_length)
        self.num_neighbours = int(num_neighbours)
        self.verbose = bool(verbose)
        self.cache_dir = cache_dir
        self._estimator_factory = estimator_factory
        self.diagnostics_: dict = {}
        self.is_fitted_ = False

    @staticmethod
    def is_available() -> bool:
        """Return whether the optional CausalPFN package is importable by name."""
        try:
            return importlib.util.find_spec("causalpfn") is not None
        except (ImportError, ModuleNotFoundError, ValueError):
            return False

    def _factory_and_device(self):
        if self._estimator_factory is not None:
            return self._estimator_factory, self.device or "cpu"

        try:
            import torch
            from causalpfn import CATEEstimator
        except ImportError as exc:
            raise ImportError(
                "CausalPFN is optional. Install it with "
                'pip install -e ".[phase3-causal]" (Python 3.10+).'
            ) from exc

        device = self.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        return CATEEstimator, device

    def fit(self, X, A, Y):
        x, a, y = _validate_training_data(X, A, Y)
        counts = np.bincount(a, minlength=2)
        if counts.min() < 10:
            raise ValueError("Each treatment arm must contain at least 10 rows.")

        factory, device = self._factory_and_device()
        kwargs = {
            "device": device,
            "model_path": self.model_path,
            "max_context_length": self.max_context_length,
            "max_query_length": self.max_query_length,
            "num_neighbours": self.num_neighbours,
            "verbose": self.verbose,
        }
        if self.cache_dir is not None:
            kwargs["cache_dir"] = self.cache_dir

        estimator = factory(**kwargs)
        estimator.fit(
            np.ascontiguousarray(x, dtype=np.float32),
            np.ascontiguousarray(a, dtype=np.float32),
            np.ascontiguousarray(y, dtype=np.float32),
        )

        self.estimator_ = estimator
        self.n_features_in_ = x.shape[1]
        self.device_ = device
        self.diagnostics_ = {
            "model": "CausalPFN",
            "n_control": int(counts[0]),
            "n_treated": int(counts[1]),
            "n_features": int(x.shape[1]),
            "device": device,
            "pretrained_model": self.model_path,
            "max_context_length": self.max_context_length,
            "max_query_length": self.max_query_length,
            "num_neighbours": self.num_neighbours,
        }
        self.is_fitted_ = True
        return self

    def effect(self, X) -> np.ndarray:
        if not self.is_fitted_:
            raise RuntimeError("Call fit before effect.")
        x = _validate_prediction_data(X, self.n_features_in_)
        prediction = np.asarray(
            self.estimator_.estimate_cate(np.ascontiguousarray(x, dtype=np.float32)),
            dtype=float,
        ).reshape(-1)
        if prediction.shape != (len(x),) or not np.isfinite(prediction).all():
            raise ValueError("CausalPFN returned non-finite effects or an unexpected shape.")
        return prediction

    def predict_effect(self, X) -> np.ndarray:
        """Alias matching sklearn-like estimator calling conventions."""
        return self.effect(X)

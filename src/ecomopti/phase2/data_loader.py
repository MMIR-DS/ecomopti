"""Load Phase 1 splits and cache validated Cox survival probabilities."""
import logging
from functools import lru_cache
import numpy as np
import pandas as pd
from .config import SPLITS_DIR, MODELS_DIR
from .utils import safe_load_model
from .feature_contract import load_feature_contract, survival_feature_frame

_PROCESSED_CACHE = {}
logger = logging.getLogger("phase2.data_loader")


def load_processed(split):
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unknown split: {split}")
    if split not in _PROCESSED_CACHE:
        path = SPLITS_DIR / f"{split}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Processed split not found: {path}")
        _PROCESSED_CACHE[split] = pd.read_csv(path)
        logger.info("Loaded %s into cache: %s rows", split, len(_PROCESSED_CACHE[split]))
    return _PROCESSED_CACHE[split].copy()


def load_train_processed():
    return load_processed("train")


@lru_cache(maxsize=3)
def get_cached_survival(split, horizon):
    """Return Cox survival probabilities without silent probability clipping."""
    df = load_processed(split)
    model = safe_load_model(MODELS_DIR / "cox_model.pkl", "Cox")
    features = load_feature_contract(MODELS_DIR, "cox")
    X = survival_feature_frame(df, features)
    survival = model.predict_survival_function(X, times=[horizon])
    probabilities = np.asarray(survival.loc[horizon], dtype=float).reshape(-1)
    if len(probabilities) != len(df):
        raise ValueError("Cox survival probabilities are not aligned with split rows.")
    if not np.isfinite(probabilities).all() or (
        (probabilities < 0) | (probabilities > 1)
    ).any():
        raise ValueError("Cox returned invalid survival probabilities.")
    return probabilities

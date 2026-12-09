"""Phase 3 causal benchmark configuration."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS_DIR = ROOT / "artifacts" / "phase3"
PROCESSED_DIR = ARTIFACTS_DIR / "processed"
MODELS_DIR = ROOT / "models" / "phase3"
PLOTS_DIR = ROOT / "plots" / "phase3"
RANDOM_STATE = 42
DGP_VERSION = "causal_dgp_v2"
SPLITS = ("train", "val", "test")
PROPENSITY_BOUNDS = (0.20, 0.80)
TARGET_FRACTION = 0.20
META_COLUMNS = {
    "customerID", "A", "Y", "E", "T", "p0_churn", "p1_churn", "tau_cate_churn",
    "absolute_churn_reduction", "true_propensity", "estimated_propensity",
    "dgp_version", "dgp_seed", "split_name",
}

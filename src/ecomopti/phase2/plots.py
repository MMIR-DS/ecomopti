"""
Phase 2 Plotting: All visualizations with calibration, residuals, and partial dependence.
"""

import logging
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lifelines import KaplanMeierFitter
from .metrics import compute_dynamic_auc, censoring_support_limit
from sklearn.inspection import PartialDependenceDisplay
import warnings
from sklearn.exceptions import DataConversionWarning
warnings.filterwarnings(action='ignore', category=DataConversionWarning)
# Suppress feature name warnings from sklearn/LightGBM
warnings.filterwarnings(action='ignore', category=UserWarning, message="X does not have valid feature names")

from .config import MODELS_DIR, ARTIFACTS_DIR, PLOTS_DIR, HORIZON_MONTHS, PDP_TOP_FEATURES, RANDOM_STATE
from .data_loader import load_processed, get_cached_survival  # Import from data_loader
from .utils import safe_load_model
from .feature_contract import load_feature_contract, survival_feature_frame
# Remove this import - no longer needed
# from .train_clv_model import get_cached_survival

sns.set_style("whitegrid")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
logger = logging.getLogger("phase2.plots")

# ========================================
# Define ALL functions BEFORE main()
# ========================================

def plot_cox_km_deciles(split="val"):
    """Kaplan-Meier curves by predicted risk decile."""
    df = load_processed(split)
    cox = safe_load_model(MODELS_DIR / "cox_model.pkl", "Cox")
    X = survival_feature_frame(df, load_feature_contract(MODELS_DIR, "cox"))
    
    pred_risk = cox.predict_partial_hazard(X).squeeze()
    df["risk_decile"] = pd.qcut(pred_risk.rank(method="first"), q=10, labels=False, duplicates="drop")
    
    plt.figure(figsize=(12, 7))
    km = KaplanMeierFitter()
    for decile in sorted(df["risk_decile"].unique()):
        sub = df[df["risk_decile"] == decile]
        km.fit(sub["T"], sub["E"], label=f"Decile {int(decile)}")
        km.plot_survival_function(ci_show=False)
    
    plt.title(f"Cox KM Curves ({split})")
    plt.xlabel("Time (months)")
    plt.ylabel("Survival Probability")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"cox_km_{split}.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {PLOTS_DIR / f'cox_km_{split}.png'}")

def plot_cox_hazard_ratios():
    """Hazard ratios for significant features."""
    cox = safe_load_model(MODELS_DIR / "cox_model.pkl", "Cox")
    summary = cox.summary
    sig = summary[summary["p"] < 0.05]
    dfp = sig if len(sig) > 0 else summary.head(20)
    
    hr = dfp["exp(coef)"].sort_values()
    
    plt.figure(figsize=(10, max(6, 0.3 * len(hr))))
    hr.plot(kind="barh", color="steelblue")
    plt.title("Cox Hazard Ratios")
    plt.xlabel("Hazard Ratio (>1 = Higher Risk)")
    plt.axvline(x=1, color="r", linestyle="--")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "cox_hazard_ratios.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {PLOTS_DIR / 'cox_hazard_ratios.png'}")

def plot_rsf_feature_importance():
    """Plot RSF feature importance from CSV (if available)."""
    importance_path = MODELS_DIR / "rsf_feature_importance.csv"
    
    if not importance_path.exists():
        logger.warning("RSF feature importance not found. Set COMPUTE_PERMUTATION_IMPORTANCE=True to generate.")
        return
    
    df_importance = pd.read_csv(importance_path).head(10)
    
    plt.figure(figsize=(12, 8))
    plt.barh(df_importance["feature"], df_importance["importance_mean"], color="darkgreen")
    plt.title("RSF Top 10 Features (Permutation Importance)")
    plt.xlabel("Mean Importance")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "rsf_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {PLOTS_DIR / 'rsf_importance.png'}")

def plot_clv_proxy_reconstruction():
    """Compare a fitted proxy reconstruction with its Cox-derived target."""
    model = safe_load_model(MODELS_DIR / "clv_model.pkl", "CLV")
    pre = safe_load_model(ARTIFACTS_DIR / "preprocessor_clv.pkl", "CLV Preprocessor")
    df = load_processed("val")
    
    df["survival_prob"] = get_cached_survival("val", HORIZON_MONTHS)
    df["proxy_target"] = df["survival_prob"] * df["MonthlyCharges"] * HORIZON_MONTHS
    
    X = pre.transform(df.drop(columns=["E", "T", "customerID"]))
    y_pred = model.predict(X)
    
    from sklearn.metrics import mean_absolute_error
    mae = mean_absolute_error(df["proxy_target"], y_pred)
    
    plt.figure(figsize=(10, 6))
    plt.scatter(df["proxy_target"], y_pred, alpha=0.5, s=15, color="purple")
    plt.plot([df["proxy_target"].min(), df["proxy_target"].max()], [df["proxy_target"].min(), df["proxy_target"].max()], "r--")
    plt.title(f"Six-month charge proxy: prediction vs derived target (MAE={mae:.2f})")
    plt.xlabel("Derived six-month charge proxy")
    plt.ylabel("Predicted six-month charge proxy")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "clv_proxy_reconstruction.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {PLOTS_DIR / 'clv_proxy_reconstruction.png'}")

def plot_clv_distribution():
    """Histogram of the derived proxy target and its prediction."""
    # Load predictions for the derived proxy target and model output
    pred_df = pd.read_csv(ARTIFACTS_DIR / "clv_test_predictions.csv")
    
    required_columns = {"proxy_target", "predicted_clv_proxy"}
    missing_columns = required_columns.difference(pred_df.columns)
    if missing_columns:
        raise ValueError(
            "CLV prediction artifact is missing required proxy columns: "
            f"{sorted(missing_columns)}"
        )

    plt.figure(figsize=(12, 6))
    plt.hist(
        pred_df["proxy_target"],
        bins=50,
        alpha=0.6,
        label="Derived proxy target",
        color="steelblue",
    )
    plt.hist(
        pred_df["predicted_clv_proxy"],
        bins=50,
        alpha=0.6,
        label="Predicted proxy",
        color="darkorange",
    )
    plt.title("Six-month charge proxy: target vs prediction")
    plt.xlabel("Illustrative proxy units (not observed revenue)")
    plt.ylabel("Number of customers")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "clv_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {PLOTS_DIR / 'clv_distribution.png'}")

def plot_risk_clv_scatter():
    """Descriptive Cox risk vs derived charge proxy; not a targeting recommendation."""
    df = load_processed("test")
    
    # Load models
    cox = safe_load_model(MODELS_DIR / "cox_model.pkl", "Cox")
    
    # Compute risk and CLV (ensure consistency)
    X = survival_feature_frame(df, load_feature_contract(MODELS_DIR, "cox"))
    df["risk"] = cox.predict_partial_hazard(X).squeeze()
    df["survival_prob"] = get_cached_survival("test", HORIZON_MONTHS)
    df["clv"] = df["survival_prob"] * df["MonthlyCharges"] * HORIZON_MONTHS
    
    # 🔷 SEGMENTATION: Compute median boundaries
    risk_median = df["risk"].median()
    clv_median = df["clv"].median()
    
    # Assign quadrant labels
    conditions = [
        (df["risk"] <= risk_median) & (df["clv"] >= clv_median),
        (df["risk"] > risk_median) & (df["clv"] >= clv_median),
        (df["risk"] <= risk_median) & (df["clv"] < clv_median),
        (df["risk"] > risk_median) & (df["clv"] < clv_median)
    ]
    choices = ["Lower Risk / Higher Proxy", "Higher Risk / Higher Proxy", "Lower Risk / Lower Proxy", "Higher Risk / Lower Proxy"]
    df["segment"] = np.select(conditions, choices, default="Uncategorized")
    
    # Plot setup
    plt.figure(figsize=(12, 8))
    
    # Scatter by segment (color and marker)
    colors = {"Lower Risk / Higher Proxy": "steelblue", "Higher Risk / Higher Proxy": "darkred",
              "Lower Risk / Lower Proxy": "lightgray", "Higher Risk / Lower Proxy": "orange"}
    markers = {"Lower Risk / Higher Proxy": "o", "Higher Risk / Higher Proxy": "s",
               "Lower Risk / Lower Proxy": "^", "Higher Risk / Lower Proxy": "x"}
    
    for segment in choices:
        seg_data = df[df["segment"] == segment]
        plt.scatter(seg_data["risk"], seg_data["clv"], 
                    c=colors[segment], marker=markers[segment], 
                    alpha=0.6, s=30, label=f"{segment} (n={len(seg_data)})")
    
    # Add quadrant lines (dashed)
    plt.axvline(x=risk_median, color='black', linestyle='--', alpha=0.5, 
                label=f'Median Risk ({risk_median:.2f})')
    plt.axhline(y=clv_median, color='black', linestyle='--', alpha=0.5, 
                label=f'Median proxy ({clv_median:.2f})')
    
    # 🔷 ANNOTATE: Add segment statistics
    stats_text = "\n".join([
        f"{seg}: Avg proxy={df[df['segment']==seg]['clv'].mean():.2f}, "
        f"Churn Rate={df[df['segment']==seg]['E'].mean():.1%}"
        for seg in choices
    ])
    plt.text(0.98, 0.02, stats_text, transform=plt.gca().transAxes, 
             fontsize=9, verticalalignment='bottom', horizontalalignment='right',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    # Formatting
    plt.title("Cox risk vs derived charge proxy (descriptive only)", fontsize=14, fontweight='bold')
    plt.xlabel("Cox risk score (higher = greater relative hazard)", fontsize=12)
    plt.ylabel("Six-month survival-weighted charge proxy", fontsize=12)
    plt.legend(loc='upper left', fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save plot
    plt.savefig(PLOTS_DIR / "risk_vs_clv_segmented.png", dpi=150, bbox_inches="tight")
    plt.close()
    
    # Export descriptive proxy-based segments; this is not a CRM targeting recommendation.
    export_path = ARTIFACTS_DIR / "customer_segments_test.csv"
    df[["customerID", "risk", "clv", "segment"]].to_csv(export_path, index=False)
    
    logger.info(f"Saved segmented plot: {PLOTS_DIR / 'risk_vs_clv_segmented.png'}")
    logger.info(f"Saved descriptive proxy-based segments: {export_path}")

def plot_time_dependent_roc():
    """Plot IPCW cumulative/dynamic AUC, accounting for right censoring."""
    train = load_processed("train")
    df = load_processed("val")
    model = safe_load_model(MODELS_DIR / "cox_model.pkl", "Cox")
    features = load_feature_contract(MODELS_DIR, "cox")
    X = survival_feature_frame(df, features)
    risk = np.asarray(model.predict_partial_hazard(X)).reshape(-1)
    censoring_limit = censoring_support_limit(train)
    supported = [
        h for h in (6, 12, 18)
        if h < min(train["T"].max(), df["T"].max(), censoring_limit)
    ]
    if not supported:
        raise ValueError("No supported horizons for cumulative/dynamic AUC plot.")
    aucs, mean_auc = compute_dynamic_auc(train, df, risk, supported)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(supported, aucs, marker="o", label=f"Mean AUC = {mean_auc:.3f}")
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Horizon (months)")
    ax.set_ylabel("Cumulative/dynamic AUC (IPCW)")
    ax.set_title("Cox time-dependent discrimination (censoring-aware)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "cox_time_dependent_roc.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved censoring-aware dynamic AUC plot.")

def plot_clv_residuals():
    """Residuals against the Cox-derived charge proxy, not observed CLV."""
    df = load_processed("test")
    model = safe_load_model(MODELS_DIR / "clv_model.pkl", "CLV")
    pre = safe_load_model(ARTIFACTS_DIR / "preprocessor_clv.pkl", "CLV Preprocessor")
    
    # ✅ FIX: Compute survival_prob first - it's not saved in raw data
    df["survival_prob"] = get_cached_survival("test", HORIZON_MONTHS)
    
    X = pre.transform(df.drop(columns=["E", "T", "customerID", "survival_prob"]))
    fitted = model.predict(X)
    proxy_target = df["survival_prob"] * df["MonthlyCharges"] * HORIZON_MONTHS
    proxy_residuals = proxy_target - fitted
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Residuals vs Fitted
    ax1.scatter(fitted, proxy_residuals, alpha=0.3, s=10)
    ax1.axhline(y=0, color='r', linestyle='--', alpha=0.5)
    ax1.set_xlabel("Fitted six-month charge proxy")
    ax1.set_ylabel("Proxy residuals")
    ax1.set_title("Proxy residuals vs fitted")
    
    # Residual Distribution
    ax2.hist(proxy_residuals, bins=50, alpha=0.7, color='steelblue', density=True)
    ax2.set_xlabel("Proxy residuals")
    ax2.set_ylabel("Density")
    ax2.set_title("Proxy residual distribution")
    
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "clv_residuals.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {PLOTS_DIR / 'clv_residuals.png'}")

def plot_clv_partial_dependence():
    """
    Partial dependence plots for CLV model features.
    Dynamically selects from valid features to avoid leakage.
    """
    model = safe_load_model(MODELS_DIR / "clv_model.pkl", "CLV")
    pre = safe_load_model(ARTIFACTS_DIR / "preprocessor_clv.pkl", "CLV Preprocessor")
    
    # Load test data
    df = load_processed("test")
    df["survival_prob"] = get_cached_survival("test", HORIZON_MONTHS)
    
    # Transform features (validates leakage removal)
    drop_cols = ["E", "T", "customerID", "survival_prob"]
    X_raw = df.drop(columns=drop_cols)
    X = pre.transform(X_raw)
    feature_names = pre.get_feature_names_out()
    
    # 🔷 DYNAMIC FEATURE MATCHING: Find features that actually exist
    available_features = []
    for i, fname in enumerate(feature_names):
        if any(target in fname for target in PDP_TOP_FEATURES):
            available_features.append(i)
    
    # Safety: Ensure we have at least 2 features
    if len(available_features) < 2:
        logger.warning(
            f"Only {len(available_features)} PDP features found. "
            f"Available: {[feature_names[i] for i in available_features]}"
        )
        # Fallback: Use first 2 valid features
        available_features = list(range(min(2, len(feature_names))))
    
    # Generate one axis per selected feature to avoid axes/feature-count mismatch.
    selected_features = available_features[:3]
    try:
        fig, axes = plt.subplots(
            1, len(selected_features),
            figsize=(6 * len(selected_features), 6),
            squeeze=False,
        )
        PartialDependenceDisplay.from_estimator(
            model,
            X,
            features=selected_features,
            feature_names=feature_names,
            kind="both",
            subsample=800,
            random_state=RANDOM_STATE,
            grid_resolution=20,
            ax=axes.ravel(),
        )
        fig.suptitle("Six-month charge proxy: top non-leakage features")
        for axis in axes.ravel():
            axis.set_xlabel("Feature value")
            axis.set_ylabel("Partial dependence (proxy units)")
        fig.tight_layout()
        plt.savefig(
            PLOTS_DIR / "clv_partial_dependence.png",
            dpi=150,
            bbox_inches="tight",
        )
        plt.close(fig)
        logger.info("Saved proxy partial-dependence plot for %s",
                    [feature_names[i] for i in selected_features])

    except Exception as e:
        logger.error(f"PDP generation failed: {e}")
        raise  # Fail fast in CI/CD

def main():
    """Generate all plots including diagnostics."""
    logger.info("=" * 50)
    logger.info("GENERATING PHASE 2 PLOTS & DIAGNOSTICS")
    logger.info("=" * 50)
    
    # Original charts
    plot_cox_km_deciles("val")
    plot_cox_hazard_ratios()
    plot_rsf_feature_importance()
    plot_clv_proxy_reconstruction()
    # Calibration is omitted until a censoring-aware calibration estimator exists.
    plot_clv_distribution()
    plot_risk_clv_scatter()
    

    # NEW: Diagnostic plots
    logger.info("\n📊 Generating model diagnostics...")
    plot_time_dependent_roc()
    plot_clv_residuals()
    plot_clv_partial_dependence()
    
    logger.info(f"✅ All plots saved to {PLOTS_DIR}")

if __name__ == "__main__":
    main()
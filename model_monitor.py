"""
Model Monitoring & Drift Detection Module
Indian Hospitals Patient Readmission Risk Predictor

This module implements production-grade model health monitoring using two
industry-standard statistical approaches:

1. Population Stability Index (PSI) — quantifies feature distribution drift
   between training reference data and new incoming patient records.

2. Kolmogorov-Smirnov (KS) Two-Sample Test — detects prediction score
   distribution shifts that signal model degradation in production.

PSI Interpretation (industry standard):
    PSI < 0.10  →  Stable        (no action required)
    PSI 0.10–0.25 →  Moderate drift  (investigate feature pipeline)
    PSI > 0.25  →  Significant drift (trigger model retraining workflow)

Author: Hitendra Singh Panwar
Date: 23 May 2026
"""

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from scipy import stats


# =====================================================================
# 1. POPULATION STABILITY INDEX (PSI)
# =====================================================================

def compute_psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    """
    Computes the Population Stability Index (PSI) between a reference
    (training) distribution and a new production distribution.

    PSI is the industry-standard metric for quantifying input feature drift
    in financial risk and healthcare predictive modelling systems. It was
    originally developed by credit risk teams at large US banks and has
    since been widely adopted in clinical AI governance frameworks.

    Mathematical Definition:
        PSI = sum[ (Actual_i - Expected_i) * ln(Actual_i / Expected_i) ]
        where i indexes each bucket of the binned distributions.

    Epsilon Correction:
        A small epsilon (1e-6) is added to all proportions to prevent
        log(0) and division-by-zero errors in empty bins.

    Args:
        expected (np.ndarray): Reference (training) feature distribution values.
        actual (np.ndarray): New (production) feature distribution values.
        buckets (int): Number of discrete bins for distribution comparison.
                       Default 10 is the industry standard for PSI.

    Returns:
        float: Scalar PSI score.

    PSI Interpretation:
        < 0.10   →  Stable distribution
        0.10–0.25 →  Moderate drift — investigate
        > 0.25   →  Significant drift — retrain model
    """
    # Remove NaN values to prevent bin-edge corruption
    expected_clean = np.array(expected, dtype=float)
    actual_clean = np.array(actual, dtype=float)
    expected_clean = expected_clean[~np.isnan(expected_clean)]
    actual_clean = actual_clean[~np.isnan(actual_clean)]

    if len(expected_clean) == 0 or len(actual_clean) == 0:
        return 0.0

    # Compute bin edges from the reference (expected) distribution
    # Using percentile-based bins gives uniform expected bucket populations
    bin_edges = np.percentile(expected_clean, np.linspace(0, 100, buckets + 1))
    bin_edges = np.unique(bin_edges)  # Deduplicate identical edge values

    if len(bin_edges) < 2:
        return 0.0

    # Compute bin frequencies
    expected_counts, _ = np.histogram(expected_clean, bins=bin_edges)
    actual_counts, _ = np.histogram(actual_clean, bins=bin_edges)

    # Convert to proportions (epsilon correction prevents log(0))
    epsilon = 1e-6
    expected_pct = expected_counts / (len(expected_clean) + epsilon)
    actual_pct = actual_counts / (len(actual_clean) + epsilon)

    # Add epsilon to zero buckets
    expected_pct = np.where(expected_pct == 0, epsilon, expected_pct)
    actual_pct = np.where(actual_pct == 0, epsilon, actual_pct)

    # PSI formula: sum((actual - expected) * ln(actual / expected))
    psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))

    return float(round(psi, 6))


def _classify_psi(psi_score: float) -> str:
    """
    Classifies a numeric PSI score into a human-readable drift status category.

    Args:
        psi_score (float): Computed PSI value.

    Returns:
        str: One of "Stable", "Moderate Drift", or "Significant Drift".
    """
    if psi_score < 0.10:
        return "Stable"
    elif psi_score <= 0.25:
        return "Moderate Drift"
    else:
        return "Significant Drift"


# =====================================================================
# 2. FEATURE-LEVEL DRIFT REPORT
# =====================================================================

def feature_drift_report(
    X_train_ref: pd.DataFrame,
    X_new: pd.DataFrame,
    buckets: int = 10
) -> pd.DataFrame:
    """
    Computes PSI for each numeric feature comparing reference training distributions
    to new incoming patient batch data, returning a structured drift analysis table.

    Only numeric columns present in both dataframes are evaluated. Categorical
    columns are encoded as integer codes before PSI computation.

    Args:
        X_train_ref (pd.DataFrame): Reference feature matrix from model training.
        X_new (pd.DataFrame): New patient feature matrix from production uploads.
        buckets (int): PSI binning granularity (default: 10).

    Returns:
        pd.DataFrame: Drift report with columns:
            - feature (str): Feature name
            - psi_score (float): Computed PSI value
            - drift_status (str): "Stable" | "Moderate Drift" | "Significant Drift"
            - reference_mean (float): Mean of reference distribution
            - new_mean (float): Mean of incoming distribution
            - mean_shift_pct (float): Percentage change in mean value
    """
    # Identify common columns (skip non-numeric safely with coercion)
    common_cols = [c for c in X_train_ref.columns if c in X_new.columns]

    records = []
    for col in common_cols:
        ref_series = X_train_ref[col].copy()
        new_series = X_new[col].copy()

        # Encode categorical columns as numeric codes for PSI
        if ref_series.dtype == object or str(ref_series.dtype) == "category":
            # Combine vocabularies so encoding is consistent
            all_cats = pd.Categorical(
                pd.concat([ref_series, new_series], ignore_index=True)
            )
            ref_series = pd.Categorical(ref_series, categories=all_cats.categories).codes.astype(float)
            new_series = pd.Categorical(new_series, categories=all_cats.categories).codes.astype(float)
        elif ref_series.dtype == bool:
            ref_series = ref_series.astype(float)
            new_series = new_series.astype(float)
        else:
            ref_series = pd.to_numeric(ref_series, errors="coerce")
            new_series = pd.to_numeric(new_series, errors="coerce")

        psi = compute_psi(ref_series.values, new_series.values, buckets=buckets)
        status = _classify_psi(psi)

        ref_mean = float(ref_series.mean()) if not ref_series.isna().all() else np.nan
        new_mean = float(new_series.mean()) if not new_series.isna().all() else np.nan

        if ref_mean and ref_mean != 0 and not np.isnan(ref_mean) and not np.isnan(new_mean):
            mean_shift = round(((new_mean - ref_mean) / abs(ref_mean)) * 100, 2)
        else:
            mean_shift = np.nan

        records.append({
            "feature": col,
            "psi_score": psi,
            "drift_status": status,
            "reference_mean": round(ref_mean, 4) if not np.isnan(ref_mean) else None,
            "new_mean": round(new_mean, 4) if not np.isnan(new_mean) else None,
            "mean_shift_pct": mean_shift
        })

    drift_df = pd.DataFrame(records)
    # Sort by PSI score descending — most-drifted features appear first
    drift_df = drift_df.sort_values(by="psi_score", ascending=False).reset_index(drop=True)

    return drift_df


# =====================================================================
# 3. PREDICTION DRIFT REPORT (KS TEST)
# =====================================================================

def prediction_drift_report(
    y_pred_ref: np.ndarray,
    y_pred_new: np.ndarray
) -> dict:
    """
    Detects distribution shift in model output scores between a reference
    prediction set and a new incoming production batch using the two-sample
    Kolmogorov-Smirnov (KS) test.

    The KS statistic measures the maximum absolute difference between the
    two empirical cumulative distribution functions (CDFs). A large KS
    statistic with low p-value indicates the predictions come from different
    underlying distributions — a strong signal of model performance degradation.

    KS Test Interpretation:
        p-value < 0.05  →  Statistically significant difference detected
        KS stat > 0.15  →  Practically significant shift in prediction CDF
                           (both conditions must hold for drift_detected=True)
        Note: Large sample sizes (>200) make KS highly sensitive; the 0.15
        threshold filters out statistically-significant-but-negligible shifts.

    Args:
        y_pred_ref (np.ndarray): Reference prediction probabilities (e.g., on test set).
        y_pred_new (np.ndarray): New incoming prediction probabilities from production.

    Returns:
        dict: Keys:
            - ks_statistic (float): KS test D-statistic
            - p_value (float): Two-tailed p-value
            - drift_detected (bool): True if p < 0.05 AND KS stat > 0.15
            - mean_ref (float): Mean prediction score in reference set
            - mean_new (float): Mean prediction score in new set
            - interpretation (str): Plain-English summary for clinical report
    """
    ref_clean = np.array(y_pred_ref, dtype=float)
    new_clean = np.array(y_pred_new, dtype=float)
    ref_clean = ref_clean[~np.isnan(ref_clean)]
    new_clean = new_clean[~np.isnan(new_clean)]

    if len(ref_clean) == 0 or len(new_clean) == 0:
        return {
            "ks_statistic": None,
            "p_value": None,
            "drift_detected": False,
            "mean_ref": None,
            "mean_new": None,
            "interpretation": "Insufficient data to perform KS test."
        }

    ks_stat, p_value = stats.ks_2samp(ref_clean, new_clean)

    # Require BOTH statistical significance (p < 0.05) AND practical significance
    # (KS > 0.15) to avoid false alarms on large samples where trivial differences
    # produce low p-values. The 0.15 threshold is the industry standard for
    # clinical AI prediction score monitoring.
    drift_detected = bool(p_value < 0.05 and ks_stat > 0.15)

    mean_ref = float(np.mean(ref_clean))
    mean_new = float(np.mean(new_clean))
    mean_delta = mean_new - mean_ref

    if drift_detected:
        direction = "higher" if mean_delta > 0 else "lower"
        interpretation = (
            f"Significant prediction drift detected (KS={ks_stat:.4f}, p={p_value:.4f}). "
            f"New patient batch predictions are systematically {direction} "
            f"(mean shift: {abs(mean_delta)*100:.1f} percentage points). "
            f"Recommend model re-evaluation and potential retraining on recent data."
        )
    elif p_value < 0.05:
        interpretation = (
            f"Mild statistical shift detected (KS={ks_stat:.4f}, p={p_value:.4f}) "
            f"but within acceptable bounds. Monitor closely over next 2–4 weeks."
        )
    else:
        interpretation = (
            f"Prediction distribution is stable (KS={ks_stat:.4f}, p={p_value:.4f}). "
            f"No drift detected. Model performance is consistent with training baselines."
        )

    return {
        "ks_statistic": round(ks_stat, 6),
        "p_value": round(p_value, 6),
        "drift_detected": drift_detected,
        "mean_ref": round(mean_ref, 4),
        "mean_new": round(mean_new, 4),
        "interpretation": interpretation
    }


# =====================================================================
# 4. STREAMLIT DRIFT DASHBOARD
# =====================================================================

def show_drift_dashboard(drift_df: pd.DataFrame) -> None:
    """
    Renders an interactive model drift monitoring dashboard in Streamlit.

    Displays a color-coded Plotly horizontal bar chart of PSI scores for
    each feature, with visual thresholds at 0.10 (Moderate) and 0.25
    (Significant drift). Emits automated retraining warnings for critical
    features.

    Color Scheme:
        Green  (#16A34A) — PSI < 0.10   → Stable
        Orange (#F59E0B) — PSI 0.10–0.25 → Moderate Drift
        Red    (#DC2626) — PSI > 0.25   → Significant Drift — Retrain

    Args:
        drift_df (pd.DataFrame): Output from `feature_drift_report()`.
    """
    if drift_df is None or len(drift_df) == 0:
        st.info("No drift data available to display.")
        return

    # Retraining alert for critical drift
    critical_features = drift_df[drift_df["psi_score"] > 0.25]["feature"].tolist()
    moderate_features = drift_df[
        (drift_df["psi_score"] >= 0.10) & (drift_df["psi_score"] <= 0.25)
    ]["feature"].tolist()

    if critical_features:
        st.error(
            f"CRITICAL MODEL DRIFT DETECTED in: `{', '.join(critical_features)}`. "
            "PSI > 0.25 indicates the incoming patient population has significantly "
            "shifted from training data. Immediate model retraining is strongly recommended. "
            "Contact your ML Operations team."
        )
    elif moderate_features:
        st.warning(
            f"Moderate feature drift observed in: `{', '.join(moderate_features)}`. "
            "PSI between 0.10–0.25. Monitor weekly and investigate data pipeline changes."
        )
    else:
        st.success(
            "All features are stable (PSI < 0.10). "
            "Model input distributions are consistent with training baselines."
        )

    # Assign colors per drift status
    color_map = {
        "Stable": "#16A34A",
        "Moderate Drift": "#F59E0B",
        "Significant Drift": "#DC2626"
    }
    bar_colors = drift_df["drift_status"].map(color_map).fillna("#94A3B8")

    # Sort features by PSI for clean chart display
    drift_sorted = drift_df.sort_values("psi_score", ascending=True)
    bar_colors_sorted = drift_sorted["drift_status"].map(color_map).fillna("#94A3B8")

    fig = go.Figure(go.Bar(
        x=drift_sorted["psi_score"],
        y=drift_sorted["feature"],
        orientation="h",
        marker_color=bar_colors_sorted.tolist(),
        text=drift_sorted["psi_score"].apply(lambda v: f"{v:.4f}"),
        textposition="outside",
        hovertemplate=(
            "<b>%{y}</b><br>"
            "PSI Score: %{x:.4f}<br>"
            "Status: %{customdata}<extra></extra>"
        ),
        customdata=drift_sorted["drift_status"]
    ))

    # Threshold reference lines
    fig.add_vline(
        x=0.10, line_dash="dash", line_color="#F59E0B", line_width=1.5,
        annotation_text="Moderate (0.10)", annotation_position="top",
        annotation_font=dict(color="#F59E0B", size=10)
    )
    fig.add_vline(
        x=0.25, line_dash="dash", line_color="#DC2626", line_width=1.5,
        annotation_text="Significant (0.25)", annotation_position="top",
        annotation_font=dict(color="#DC2626", size=10)
    )

    fig.update_layout(
        template="plotly_white",
        height=max(350, len(drift_df) * 30),
        xaxis_title="Population Stability Index (PSI)",
        yaxis_title="Clinical Feature",
        xaxis=dict(range=[0, max(drift_df["psi_score"].max() * 1.3, 0.30)]),
        margin=dict(l=15, r=60, t=20, b=20),
    )

    st.plotly_chart(fig, use_container_width=True)

    # Detailed table
    with st.expander("View Full Feature Drift Table"):
        styled_df = drift_df.style.apply(
            lambda row: [
                "background-color: #FEF2F2; color: #991B1B"
                if row["drift_status"] == "Significant Drift"
                else "background-color: #FFFBEB; color: #92400E"
                if row["drift_status"] == "Moderate Drift"
                else "background-color: #ECFDF5; color: #065F46"
                for _ in row
            ],
            axis=1
        )
        st.dataframe(styled_df, height=300)

    st.caption(
        "PSI (Population Stability Index) measures feature distribution shift between training "
        "reference data and new production batches. Values above 0.25 indicate the model may "
        "be operating outside its training envelope and require retraining validation."
    )

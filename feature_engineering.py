"""
feature_engineering.py
Derives new features from raw data and computes feature importance.
"""

import pandas as pd
import numpy as np
from scipy import stats
import logging

logger = logging.getLogger(__name__)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds derived features that improve classification accuracy.
    Based on herpetological domain knowledge.
    """
    df = df.copy()

    # Body Mass Index proxy (length-to-weight ratio)
    df["length_weight_ratio"] = df["body_length_cm"] / (df["weight_kg"] + 1e-6)

    # Thermal preference bin
    df["thermal_category"] = pd.cut(
        df["habitat_temp_c"],
        bins=[0, 15, 25, 35, 50],
        labels=["cool", "moderate", "warm", "hot"]
    ).astype(str)

    # Combined environment score
    df["environment_score"] = (
        df["habitat_temp_c"] / 40 * 0.5 +
        df["humidity_pref"] / 100 * 0.5
    ).round(4)

    # Log transforms for skewed features
    df["log_body_length"] = np.log1p(df["body_length_cm"])
    df["log_weight"] = np.log1p(df["weight_kg"])

    # Seasonality flag (peak reptile activity months: Apr-Sep)
    df["peak_season"] = df["month_observed"].apply(
        lambda m: 1 if 4 <= m <= 9 else 0
    )

    logger.info(f"Feature engineering complete. Shape: {df.shape}")
    return df


def compute_correlations(df: pd.DataFrame, numeric_cols: list) -> pd.DataFrame:
    """Returns Pearson correlation matrix for numeric columns."""
    return df[numeric_cols].corr()


def generate_insights(df: pd.DataFrame, feature_importances: dict = None) -> list:
    """
    Auto-generates human-readable insights from statistical analysis
    and feature importance values.
    """
    insights = []

    # 1. Most common species
    top_species = df["species"].value_counts().idxmax()
    top_pct = df["species"].value_counts(normalize=True).max() * 100
    insights.append({
        "icon": "🦎",
        "title": "Dominant Species",
        "text": f"{top_species} is the most represented species ({top_pct:.1f}% of dataset).",
        "type": "info"
    })

    # 2. Temperature vs species
    temp_by_species = df.groupby("species")["habitat_temp_c"].mean()
    hottest = temp_by_species.idxmax()
    coolest = temp_by_species.idxmin()
    insights.append({
        "icon": "🌡️",
        "title": "Temperature Preference",
        "text": f"{hottest} prefers the hottest habitats (avg {temp_by_species[hottest]:.1f}°C), "
                f"while {coolest} thrives in cooler conditions ({temp_by_species[coolest]:.1f}°C).",
        "type": "warning"
    })

    # 3. Venomous stats
    if "venomous" in df.columns:
        venom_pct = df["venomous"].mean() * 100
        insights.append({
            "icon": "⚠️",
            "title": "Venomous Species Alert",
            "text": f"{venom_pct:.1f}% of classified specimens are venomous. "
                    f"Snake classification precision is critical for field safety.",
            "type": "danger"
        })

    # 4. Largest species
    largest = df.groupby("species")["body_length_cm"].mean().idxmax()
    insights.append({
        "icon": "📏",
        "title": "Size Distribution",
        "text": f"{largest} has the greatest average body length — "
                f"morphological features like size are strong classification signals.",
        "type": "success"
    })

    # 5. Feature importance insight
    if feature_importances:
        top_feat = max(feature_importances, key=feature_importances.get)
        top_val = feature_importances[top_feat] * 100
        insights.append({
            "icon": "🧠",
            "title": "Top Predictive Feature",
            "text": f"'{top_feat.replace('_', ' ').title()}' is the strongest predictor "
                    f"({top_val:.1f}% importance). Focus data collection on this attribute.",
            "type": "info"
        })

    # 6. Humidity correlation
    if "humidity_pref" in df.columns:
        humid_frog = df[df["species"] == "Frog"]["humidity_pref"].mean()
        insights.append({
            "icon": "💧",
            "title": "Humidity-Species Link",
            "text": f"Amphibian species like Frog prefer high humidity (avg {humid_frog:.0f}%). "
                    f"Humidity is a key differentiator between reptile and amphibian classes.",
            "type": "info"
        })

    # 7. Dataset quality
    avg_conf = df["confidence_score"].mean() * 100
    avg_quality = df["image_quality_score"].mean() * 100
    insights.append({
        "icon": "📊",
        "title": "Dataset Quality",
        "text": f"Mean classification confidence: {avg_conf:.1f}%. "
                f"Average image quality score: {avg_quality:.1f}%. "
                f"High-quality images strongly correlate with accurate predictions.",
        "type": "success"
    })

    return insights

"""
evaluate.py
Computes classification metrics, confusion matrix, and ROC curves.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)
from sklearn.preprocessing import label_binarize
import plotly.graph_objects as go
import plotly.express as px
import logging

logger = logging.getLogger(__name__)

DARK_BG = "#0A0F1E"
CARD_BG = "#111827"
ACCENT = "#00FFB3"
TEXT = "#E2E8F0"


def compute_metrics(y_true, y_pred, classes: list) -> dict:
    """Returns a dict of key classification metrics."""
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision_macro": round(precision_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "recall_macro": round(recall_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "f1_macro": round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "report": classification_report(y_true, y_pred, target_names=classes, output_dict=True),
    }


def plot_confusion_matrix(y_true, y_pred, classes: list) -> go.Figure:
    """Plotly confusion matrix heatmap with dark theme."""
    cm = confusion_matrix(y_true, y_pred)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    # Build annotation text
    annotations = []
    for i in range(len(classes)):
        for j in range(len(classes)):
            annotations.append(dict(
                x=classes[j], y=classes[i],
                text=f"{cm[i,j]}<br><sub>{cm_pct[i,j]:.0f}%</sub>",
                showarrow=False,
                font=dict(color="white" if cm_pct[i, j] > 40 else "#aaa", size=9)
            ))

    fig = go.Figure(go.Heatmap(
        z=cm_pct,
        x=classes, y=classes,
        colorscale=[
            [0, "#0D1117"], [0.3, "#003366"],
            [0.6, "#0066CC"], [1.0, "#00FFB3"]
        ],
        showscale=True,
        colorbar=dict(title="% Correct", tickfont=dict(color=TEXT)),
    ))
    fig.update_layout(
        title=dict(text="Confusion Matrix", font=dict(color=ACCENT, size=18)),
        paper_bgcolor=DARK_BG, plot_bgcolor=DARK_BG,
        xaxis=dict(title="Predicted", tickfont=dict(color=TEXT, size=9), color=TEXT),
        yaxis=dict(title="Actual", tickfont=dict(color=TEXT, size=9), color=TEXT,
                   autorange="reversed"),
        annotations=annotations,
        height=520,
        margin=dict(l=10, r=10, t=50, b=10),
    )
    return fig


def plot_roc_curves(model, X_test, y_test, classes: list, n_classes: int) -> go.Figure:
    """One-vs-Rest ROC curves for all classes."""
    y_bin = label_binarize(y_test, classes=list(range(n_classes)))
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)
    else:
        return go.Figure()

    fig = go.Figure()
    colors = px.colors.qualitative.Light24

    for i, cls in enumerate(classes[:n_classes]):
        if y_bin.shape[1] <= i:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_score[:, i])
        roc_auc = auc(fpr, tpr)
        fig.add_trace(go.Scatter(
            x=fpr, y=tpr,
            name=f"{cls} (AUC={roc_auc:.2f})",
            line=dict(width=2, color=colors[i % len(colors)])
        ))

    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        line=dict(dash="dash", color="gray", width=1),
        showlegend=False
    ))
    fig.update_layout(
        title=dict(text="ROC Curves — One vs Rest", font=dict(color=ACCENT, size=16)),
        xaxis=dict(title="False Positive Rate", color=TEXT, gridcolor="#1E293B"),
        yaxis=dict(title="True Positive Rate", color=TEXT, gridcolor="#1E293B"),
        paper_bgcolor=DARK_BG, plot_bgcolor=DARK_BG,
        legend=dict(bgcolor=CARD_BG, font=dict(color=TEXT, size=9)),
        height=450, margin=dict(l=10, r=10, t=50, b=10),
    )
    return fig


def plot_feature_importance(importances: np.ndarray, feature_names: list,
                             top_n: int = 15, model_name: str = "") -> go.Figure:
    """Horizontal bar chart of top feature importances."""
    if len(importances) == 0:
        return go.Figure()

    df = pd.DataFrame({
        "Feature": feature_names[:len(importances)],
        "Importance": importances
    }).sort_values("Importance", ascending=True).tail(top_n)

    fig = go.Figure(go.Bar(
        x=df["Importance"], y=df["Feature"],
        orientation="h",
        marker=dict(
            color=df["Importance"],
            colorscale=[[0, "#003366"], [0.5, "#0066CC"], [1, "#00FFB3"]],
            showscale=False
        ),
        text=[f"{v:.3f}" for v in df["Importance"]],
        textposition="outside",
        textfont=dict(color=TEXT, size=10)
    ))
    fig.update_layout(
        title=dict(text=f"Feature Importance — {model_name}", font=dict(color=ACCENT, size=16)),
        paper_bgcolor=DARK_BG, plot_bgcolor=DARK_BG,
        xaxis=dict(color=TEXT, gridcolor="#1E293B"),
        yaxis=dict(color=TEXT),
        height=420, margin=dict(l=10, r=80, t=50, b=10),
    )
    return fig


def plot_per_class_metrics(report: dict, classes: list) -> go.Figure:
    """Grouped bar chart: precision / recall / f1 per species."""
    rows = []
    for cls in classes:
        if cls in report:
            m = report[cls]
            rows.append({
                "Species": cls,
                "Precision": round(m["precision"], 3),
                "Recall": round(m["recall"], 3),
                "F1-Score": round(m["f1-score"], 3),
            })
    df = pd.DataFrame(rows)

    fig = go.Figure()
    palette = {"Precision": "#00FFB3", "Recall": "#60A5FA", "F1-Score": "#F59E0B"}
    for metric, color in palette.items():
        fig.add_trace(go.Bar(
            name=metric, x=df["Species"], y=df[metric],
            marker_color=color, opacity=0.85
        ))

    fig.update_layout(
        title=dict(text="Per-Class Metrics", font=dict(color=ACCENT, size=16)),
        barmode="group",
        paper_bgcolor=DARK_BG, plot_bgcolor=DARK_BG,
        xaxis=dict(color=TEXT, tickangle=-30, gridcolor="#1E293B"),
        yaxis=dict(color=TEXT, range=[0, 1.05], gridcolor="#1E293B"),
        legend=dict(bgcolor=CARD_BG, font=dict(color=TEXT)),
        height=400, margin=dict(l=10, r=10, t=50, b=60),
    )
    return fig

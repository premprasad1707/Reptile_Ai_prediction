"""
app.py  —  ReptileAI: Predictive Analytics Dashboard
A production-grade ML dashboard for reptile species classification,
built from the research paper "Reptile Classification using Machine Learning".

Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
import io
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))


def hex_to_rgba(hex_color, alpha=0.2):
    hex_color = hex_color.lstrip("#")
    if len(hex_color) == 3:
        hex_color = "".join(char * 2 for char in hex_color)
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"

# ── Page config (MUST be first Streamlit call) ──────────────────────────────
st.set_page_config(
    page_title="ReptileAI | ML Dashboard",
    page_icon="🦎",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Dark glassmorphism CSS ───────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Root & body ── */
:root {
    --bg-deep:   #060B18;
    --bg-card:   #0D1627;
    --bg-glass:  rgba(13,22,39,0.72);
    --accent:    #00FFB3;
    --accent2:   #3B82F6;
    --accent3:   #F59E0B;
    --danger:    #EF4444;
    --text:      #E2E8F0;
    --muted:     #64748B;
    --border:    rgba(0,255,179,0.15);
}

html, body, [data-testid="stApp"] {
    background: var(--bg-deep);
    background-image:
        radial-gradient(ellipse 80% 50% at 10% 0%, rgba(0,255,179,0.06) 0%, transparent 60%),
        radial-gradient(ellipse 60% 40% at 90% 100%, rgba(59,130,246,0.07) 0%, transparent 60%);
    font-family: 'Space Grotesk', sans-serif;
    color: var(--text);
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--bg-card) !important;
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] * { color: var(--text) !important; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: var(--bg-card);
    border-radius: 12px;
    border: 1px solid var(--border);
    padding: 4px;
    gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    color: var(--muted) !important;
    border-radius: 8px;
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 600;
    font-size: 0.88rem;
    padding: 8px 18px;
    transition: all 0.2s;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(0,255,179,0.15), rgba(59,130,246,0.15)) !important;
    color: var(--accent) !important;
    border: 1px solid var(--border) !important;
}
.stTabs [data-baseweb="tab-panel"] {
    background: transparent;
    padding-top: 20px;
}

/* ── KPI cards ── */
.kpi-grid { display: grid; grid-template-columns: repeat(4,1fr); gap: 16px; margin-bottom: 24px; }
.kpi-card {
    background: var(--bg-glass);
    backdrop-filter: blur(12px);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 20px 24px;
    position: relative;
    overflow: hidden;
    transition: transform 0.2s, border-color 0.2s;
}
.kpi-card::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, var(--accent), var(--accent2));
    border-radius: 16px 16px 0 0;
}
.kpi-card:hover { transform: translateY(-3px); border-color: var(--accent); }
.kpi-label { font-size: 0.75rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 6px; }
.kpi-value { font-size: 2rem; font-weight: 700; color: var(--accent); font-family: 'JetBrains Mono', monospace; }
.kpi-sub { font-size: 0.75rem; color: var(--muted); margin-top: 4px; }
.kpi-icon { position: absolute; top: 18px; right: 20px; font-size: 1.8rem; opacity: 0.3; }

/* ── Insight cards ── */
.insight-card {
    background: var(--bg-glass);
    backdrop-filter: blur(8px);
    border-radius: 14px;
    border: 1px solid var(--border);
    padding: 16px 20px;
    margin-bottom: 12px;
    display: flex;
    gap: 14px;
    align-items: flex-start;
    transition: border-color 0.2s;
}
.insight-card:hover { border-color: var(--accent); }
.insight-icon { font-size: 1.6rem; flex-shrink: 0; }
.insight-title { font-weight: 700; font-size: 0.9rem; color: var(--accent); margin-bottom: 4px; }
.insight-text { font-size: 0.82rem; color: var(--text); line-height: 1.5; }
.insight-danger { border-color: rgba(239,68,68,0.3); }
.insight-danger .insight-title { color: #EF4444; }
.insight-warning { border-color: rgba(245,158,11,0.3); }
.insight-warning .insight-title { color: #F59E0B; }
.insight-success { border-color: rgba(0,255,179,0.3); }

/* ── Weather widget ── */
.weather-card {
    background: linear-gradient(135deg, rgba(0,255,179,0.08), rgba(59,130,246,0.08));
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 24px;
    text-align: center;
    margin-bottom: 16px;
}
.weather-temp { font-size: 3rem; font-weight: 700; color: var(--accent); font-family: 'JetBrains Mono', monospace; }
.weather-city { font-size: 1rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.1em; }
.weather-cond { font-size: 0.9rem; color: var(--text); margin-top: 6px; }

/* ── Prediction gauge ── */
.gauge-wrap { text-align: center; padding: 8px; }
.pred-species {
    font-size: 2rem; font-weight: 700;
    background: linear-gradient(135deg, var(--accent), var(--accent2));
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 4px;
}
.pred-conf { font-family: 'JetBrains Mono', monospace; font-size: 3.5rem; font-weight: 700; color: var(--accent); }
.pred-label { font-size: 0.75rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.1em; }

/* ── Metric pills ── */
.metric-pill {
    display: inline-flex; align-items: center; gap: 6px;
    background: var(--bg-card); border: 1px solid var(--border);
    border-radius: 999px; padding: 4px 14px;
    font-size: 0.8rem; font-family: 'JetBrains Mono', monospace;
    color: var(--accent);
}

/* ── Form inputs dark theme ── */
.stSelectbox > div > div,
.stSlider, .stTextInput > div > div,
.stNumberInput > div > div { background: var(--bg-card) !important; color: var(--text) !important; }

/* ── Section headers ── */
.section-header {
    font-size: 1.25rem; font-weight: 700;
    color: var(--accent);
    border-left: 3px solid var(--accent);
    padding-left: 12px;
    margin: 20px 0 14px;
}

/* ── Model table ── */
.stDataFrame { background: var(--bg-card) !important; }
thead { background: var(--bg-card) !important; }

/* ── Live badge ── */
.live-dot {
    display: inline-block; width: 8px; height: 8px;
    background: var(--accent); border-radius: 50%;
    animation: pulse 1.5s infinite;
    margin-right: 6px;
}
@keyframes pulse {
    0%,100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.4; transform: scale(0.8); }
}

/* ── Logo / title ── */
.logo-wrap {
    display: flex; align-items: center; gap: 10px;
    padding: 8px 0 20px;
}
.logo-text { font-size: 1.5rem; font-weight: 700; color: var(--accent); }
.logo-sub { font-size: 0.7rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.12em; }

/* ── Hide streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1rem !important; }

/* ── Top bar ── */
.topbar {
    background: var(--bg-glass); backdrop-filter: blur(12px);
    border: 1px solid var(--border); border-radius: 14px;
    padding: 14px 24px; margin-bottom: 24px;
    display: flex; align-items: center; justify-content: space-between;
}
.topbar-title { font-size: 1.5rem; font-weight: 700; color: var(--accent); }
.topbar-sub { font-size: 0.8rem; color: var(--muted); }

/* ── Download button ── */
.stDownloadButton button {
    background: linear-gradient(135deg, rgba(0,255,179,0.15), rgba(59,130,246,0.15)) !important;
    border: 1px solid var(--border) !important;
    color: var(--accent) !important;
    border-radius: 8px !important;
    font-family: 'Space Grotesk', sans-serif !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--bg-deep); }
::-webkit-scrollbar-thumb { background: rgba(0,255,179,0.3); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ── Lazy imports (cached) ────────────────────────────────────────────────────
@st.cache_resource
def load_pipeline():
    from data_loader import generate_reptile_dataset, generate_time_series, SPECIES, SPECIES_COLORS
    from preprocessing import ReptilePreprocessor, split_data
    from feature_engineering import engineer_features, generate_insights
    from train_models import train_all_models, pick_best_model, build_comparison_df, save_model
    from evaluate import (compute_metrics, plot_confusion_matrix, plot_roc_curves,
                               plot_feature_importance, plot_per_class_metrics)
    from predict import predict_single

    # Load & preprocess
    df_raw = generate_reptile_dataset(n_samples=2500)
    df = engineer_features(df_raw)

    prep = ReptilePreprocessor()
    X, y = prep.fit_transform(df)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    # Train models
    results = train_all_models(X_train, y_train, X_val, y_val, n_classes=10)
    best_name, best_model = pick_best_model(results)

    # Eval on test set
    y_pred = best_model.predict(X_test)
    classes = prep.get_classes()
    metrics = compute_metrics(y_test, y_pred, classes)

    # Time series for forecasting
    ts_df = generate_time_series("Turtle_Tortoise", days=365)

    return {
        "df": df, "df_raw": df_raw,
        "prep": prep, "X_test": X_test, "y_test": y_test,
        "results": results, "best_name": best_name, "best_model": best_model,
        "classes": classes, "metrics": metrics,
        "ts_df": ts_df,
        "SPECIES": SPECIES, "SPECIES_COLORS": SPECIES_COLORS,
        "comp_df": build_comparison_df(results),
        # chart fns
        "plot_cm": plot_confusion_matrix,
        "plot_roc": plot_roc_curves,
        "plot_fi": plot_feature_importance,
        "plot_pcm": plot_per_class_metrics,
        "predict_single": predict_single,
        "insights_fn": generate_insights,
    }


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class='logo-wrap'>
      <span style='font-size:2rem'>🦎</span>
      <div>
        <div class='logo-text'>ReptileAI</div>
        <div class='logo-sub'>ML Analytics Dashboard</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**📁 Project**")
    st.caption("Reptile Classification using Machine Learning")
    st.caption("Based on herpetology research — CNN + ensemble ML")

    st.markdown("---")
    st.markdown("**⚙️ Settings**")
    city = st.text_input("🌍 City for weather", value="Hyderabad")
    api_key = st.text_input("🔑 OpenWeatherMap API Key", value="", type="password",
                             help="Leave blank for simulated data")
    auto_refresh = st.checkbox("🔄 Auto-refresh weather (30s)", value=False)

    st.markdown("---")
    st.markdown("**📊 Dataset**")
    n_samples = st.slider("Training samples", 500, 5000, 2500, 250)
    # (currently unused by the cached pipeline; dataset size is fixed inside load_pipeline())


    st.markdown("---")

    st.markdown("""
    <div style='font-size:0.7rem; color:#64748B; line-height:1.6'>
    <b style='color:#00FFB3'>Models Trained:</b><br>
    Logistic Regression · Random Forest<br>
    XGBoost · LightGBM · Gradient Boosting<br><br>
    <b style='color:#00FFB3'>Reference:</b><br>
    Group-50 Reptile Classification<br>
    using ML Technique, 2024
    </div>
    """, unsafe_allow_html=True)


# ── Load pipeline (with spinner) ─────────────────────────────────────────────
with st.spinner("🧬 Initialising AI pipeline — training models…"):
    P = load_pipeline()


# ── Top bar ──────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class='topbar'>
  <div>
    <div class='topbar-title'>🦎 ReptileAI — Predictive Analytics Platform</div>
    <div class='topbar-sub'>
      Classifying {len(P['df'])} specimens across {len(P['classes'])} species
      · Best model: <b style='color:#00FFB3'>{P['best_name']}</b>
      · Accuracy: <b style='color:#00FFB3'>{P['metrics']['accuracy']*100:.1f}%</b>
    </div>
  </div>
  <div style='text-align:right'>
    <span class='live-dot'></span>
    <span style='font-size:0.8rem; color:#64748B'>System Online</span>
  </div>
</div>
""", unsafe_allow_html=True)


# ── TABS ─────────────────────────────────────────────────────────────────────
tabs = st.tabs([
    "📊 Dashboard",
    "🔮 Prediction",
    "💡 Insights",
    "🌡️ Live Data",
    "🏆 Model Performance",
    "📈 Forecasting"
])


# ═══════════════════════════════════════════════════════════════════════════
# TAB 1 — DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════
with tabs[0]:
    df = P["df"]
    m = P["metrics"]
    COLORS = P["SPECIES_COLORS"]

    # KPI cards
    total = len(df)
    n_species = df["species"].nunique()
    best_acc = m["accuracy"] * 100
    venom_pct = df["venomous"].mean() * 100

    st.markdown(f"""
    <div class='kpi-grid'>
      <div class='kpi-card'>
        <div class='kpi-icon'>🗃️</div>
        <div class='kpi-label'>Total Specimens</div>
        <div class='kpi-value'>{total:,}</div>
        <div class='kpi-sub'>across all species</div>
      </div>
      <div class='kpi-card'>
        <div class='kpi-icon'>🦎</div>
        <div class='kpi-label'>Species Classified</div>
        <div class='kpi-value'>{n_species}</div>
        <div class='kpi-sub'>distinct reptile classes</div>
      </div>
      <div class='kpi-card'>
        <div class='kpi-icon'>🎯</div>
        <div class='kpi-label'>Best Model Accuracy</div>
        <div class='kpi-value'>{best_acc:.1f}%</div>
        <div class='kpi-sub'>{P["best_name"]}</div>
      </div>
      <div class='kpi-card'>
        <div class='kpi-icon'>⚠️</div>
        <div class='kpi-label'>Venomous Rate</div>
        <div class='kpi-value'>{venom_pct:.1f}%</div>
        <div class='kpi-sub'>of classified specimens</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Row 1: Species distribution + Habitat temp
    col1, col2 = st.columns([1.2, 1])

    with col1:
        st.markdown("<div class='section-header'>Species Distribution</div>", unsafe_allow_html=True)
        species_counts = df["species"].value_counts().reset_index()
        species_counts.columns = ["Species", "Count"]
        colors = [COLORS.get(s, "#888") for s in species_counts["Species"]]

        fig = go.Figure(go.Bar(
            x=species_counts["Species"], y=species_counts["Count"],
            marker=dict(color=colors, opacity=0.85),
            text=species_counts["Count"],
            textposition="outside",
            textfont=dict(color="#E2E8F0", size=10)
        ))
        fig.update_layout(
            paper_bgcolor="#060B18", plot_bgcolor="#060B18",
            xaxis=dict(color="#E2E8F0", tickangle=-30, tickfont=dict(size=10)),
            yaxis=dict(color="#E2E8F0", gridcolor="#1E293B"),
            margin=dict(l=10, r=10, t=10, b=60), height=320,
            showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("<div class='section-header'>Habitat Temperature by Species</div>", unsafe_allow_html=True)
        temp_df = df.groupby("species")["habitat_temp_c"].mean().reset_index().sort_values("habitat_temp_c", ascending=True)
        fig2 = go.Figure(go.Bar(
            x=temp_df["habitat_temp_c"], y=temp_df["species"],
            orientation="h",
            marker=dict(
                color=temp_df["habitat_temp_c"],
                colorscale=[[0, "#003366"], [0.5, "#0066CC"], [1.0, "#00FFB3"]],
                showscale=False
            ),
            text=[f"{v:.1f}°C" for v in temp_df["habitat_temp_c"]],
            textposition="outside",
            textfont=dict(color="#E2E8F0", size=10)
        ))
        fig2.update_layout(
            paper_bgcolor="#060B18", plot_bgcolor="#060B18",
            xaxis=dict(color="#E2E8F0", gridcolor="#1E293B", title="Avg Temp (°C)"),
            yaxis=dict(color="#E2E8F0"),
            margin=dict(l=10, r=60, t=10, b=10), height=320
        )
        st.plotly_chart(fig2, use_container_width=True)

    # Row 2: Correlation heatmap + body length violin
    col3, col4 = st.columns([1, 1])

    with col3:
        st.markdown("<div class='section-header'>Correlation Heatmap</div>", unsafe_allow_html=True)
        num_cols = ["body_length_cm", "weight_kg", "habitat_temp_c",
                    "tail_ratio", "humidity_pref", "confidence_score", "image_quality_score"]
        corr = df[num_cols].corr().round(2)
        fig3 = go.Figure(go.Heatmap(
            z=corr.values, x=corr.columns.tolist(), y=corr.index.tolist(),
            colorscale=[[0,"#001F5B"],[0.5,"#003399"],[1,"#00FFB3"]],
            zmid=0,
            text=corr.values.round(2),
            texttemplate="%{text}",
            textfont=dict(size=9, color="white"),
            showscale=True,
            colorbar=dict(tickfont=dict(color="#E2E8F0"), thickness=12)
        ))
        fig3.update_layout(
            paper_bgcolor="#060B18", plot_bgcolor="#060B18",
            xaxis=dict(color="#E2E8F0", tickfont=dict(size=9), tickangle=-30),
            yaxis=dict(color="#E2E8F0", tickfont=dict(size=9)),
            margin=dict(l=10, r=10, t=10, b=60), height=340
        )
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        st.markdown("<div class='section-header'>Body Length Distribution by Species</div>", unsafe_allow_html=True)
        fig4 = go.Figure()
        for sp in P["SPECIES"]:
            sub = df[df["species"] == sp]["body_length_cm"]
            fig4.add_trace(go.Box(
                y=sub, name=sp,
                marker_color=COLORS.get(sp, "#888"),
                line_color=COLORS.get(sp, "#888"),
                fillcolor=hex_to_rgba(COLORS.get(sp, "#888"), 0.2),
                boxmean=True
            ))
        fig4.update_layout(
            paper_bgcolor="#060B18", plot_bgcolor="#060B18",
            xaxis=dict(color="#E2E8F0", tickangle=-30, tickfont=dict(size=8)),
            yaxis=dict(color="#E2E8F0", gridcolor="#1E293B", title="Body Length (cm)"),
            showlegend=False,
            margin=dict(l=10, r=10, t=10, b=60), height=340
        )
        st.plotly_chart(fig4, use_container_width=True)

    # Row 3: Habitat type pie + Activity pattern
    col5, col6 = st.columns([1, 1])

    with col5:
        st.markdown("<div class='section-header'>Habitat Type Distribution</div>", unsafe_allow_html=True)
        hab = df["habitat_type"].value_counts().reset_index()
        fig5 = go.Figure(go.Pie(
            labels=hab["habitat_type"], values=hab["count"],
            hole=0.55,
            marker=dict(colors=["#00FFB3","#3B82F6","#F59E0B","#EF4444","#8B5CF6"],
                        line=dict(color="#060B18", width=2)),
            textfont=dict(color="#E2E8F0", size=11)
        ))
        fig5.update_layout(
            paper_bgcolor="#060B18",
            legend=dict(font=dict(color="#E2E8F0", size=10), bgcolor="#0D1627"),
            margin=dict(l=10, r=10, t=10, b=10), height=300
        )
        st.plotly_chart(fig5, use_container_width=True)

    with col6:
        st.markdown("<div class='section-header'>Activity Pattern Breakdown</div>", unsafe_allow_html=True)
        act = df.groupby(["species", "activity_pattern"]).size().reset_index(name="count")
        fig6 = px.bar(act, x="species", y="count", color="activity_pattern",
                      color_discrete_sequence=["#00FFB3", "#3B82F6", "#F59E0B"],
                      barmode="stack")
        fig6.update_layout(
            paper_bgcolor="#060B18", plot_bgcolor="#060B18",
            xaxis=dict(color="#E2E8F0", tickangle=-30, tickfont=dict(size=8)),
            yaxis=dict(color="#E2E8F0", gridcolor="#1E293B"),
            legend=dict(font=dict(color="#E2E8F0"), bgcolor="#0D1627"),
            margin=dict(l=10, r=10, t=10, b=60), height=300
        )
        st.plotly_chart(fig6, use_container_width=True)

    # Download dataset
    st.markdown("<div class='section-header'>Export Data</div>", unsafe_allow_html=True)
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download Dataset (CSV)", csv, "reptile_dataset.csv", "text/csv")


# ═══════════════════════════════════════════════════════════════════════════
# TAB 2 — PREDICTION
# ═══════════════════════════════════════════════════════════════════════════
with tabs[1]:
    from preprocessing import CAT_COLS, NUM_COLS

    st.markdown("<div class='section-header'>🔮 Real-Time Species Predictor</div>", unsafe_allow_html=True)
    st.caption("Enter morphological & environmental attributes to classify a reptile specimen.")

    col_form, col_result = st.columns([1.1, 1])

    with col_form:
        with st.container():
            st.markdown("**📐 Morphological Features**")
            c1, c2 = st.columns(2)
            body_length = c1.number_input("Body Length (cm)", 2.0, 600.0, 45.0, 1.0)
            weight = c2.number_input("Weight (kg)", 0.001, 500.0, 1.5, 0.1)
            tail_ratio = c1.number_input("Tail/Body Ratio", 0.1, 3.5, 1.0, 0.1)
            scale_texture = c2.selectbox("Scale Texture", ["smooth", "rough", "keeled", "granular"])
            color_pattern = c1.selectbox("Color Pattern", ["uniform", "striped", "spotted", "banded", "mottled"])
            limb_presence = c2.selectbox("Limbs Present?", [1, 0], format_func=lambda x: "Yes" if x else "No")

            st.markdown("**🌿 Environmental Features**")
            c3, c4 = st.columns(2)
            habitat_temp = c3.slider("Habitat Temp (°C)", 5.0, 50.0, 28.0, 0.5)
            humidity = c4.slider("Humidity Preference (%)", 10.0, 100.0, 65.0, 1.0)
            habitat_type = c3.selectbox("Habitat Type", ["aquatic", "terrestrial", "arboreal", "fossorial", "semi-aquatic"])
            geo_zone = c4.selectbox("Geographic Zone", ["tropical", "subtropical", "temperate", "arid", "mediterranean"])
            activity = c3.selectbox("Activity Pattern", ["diurnal", "nocturnal", "crepuscular"])
            venomous = c4.selectbox("Venomous?", [0, 1], format_func=lambda x: "Yes" if x else "No")

            st.markdown("**🖼️ Image Quality**")
            img_q = st.slider("Image Quality Score", 0.5, 1.0, 0.85, 0.01)
            conf_score = st.slider("Detection Confidence", 0.5, 1.0, 0.90, 0.01)

            model_names = [k for k, v in P["results"].items() if "model" in v]
            default_idx = model_names.index(P["best_name"]) if P["best_name"] in model_names else 0
            model_choice = st.selectbox(
                "Choose Model",
                model_names,
                index=default_idx
            )


            predict_btn = st.button("🚀 Predict Species", use_container_width=True)

    with col_result:
        if predict_btn:
            input_dict = {
                "body_length_cm": body_length, "weight_kg": weight,
                "habitat_temp_c": habitat_temp, "tail_ratio": tail_ratio,
                "humidity_pref": humidity, "image_quality_score": img_q,
                "confidence_score": conf_score, "limb_presence": limb_presence,
                "venomous": venomous, "year_observed": 2024, "month_observed": 6,
                "scale_texture": scale_texture, "color_pattern": color_pattern,
                "habitat_type": habitat_type, "geographic_zone": geo_zone,
                "activity_pattern": activity,
            }

            selected_model = P["results"][model_choice]["model"]
            with st.spinner("🧬 Running inference…"):
                time.sleep(0.4)
                result = P["predict_single"](selected_model, P["prep"], input_dict)

            if result["success"]:
                sp = result["species"]
                conf = result["confidence"]
                color = P["SPECIES_COLORS"].get(sp, "#00FFB3")

                # Gauge chart
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=conf,
                    domain={"x": [0, 1], "y": [0, 1]},
                    title={"text": "Confidence Score (%)",
                           "font": {"color": "#E2E8F0", "size": 14}},
                    number={"suffix": "%", "font": {"color": color, "size": 36,
                                                     "family": "JetBrains Mono"}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": "#64748B",
                                 "tickfont": {"color": "#64748B"}},
                        "bar": {"color": color, "thickness": 0.3},
                        "bgcolor": "#0D1627",
                        "bordercolor": "#1E293B",
                        "steps": [
                            {"range": [0, 50], "color": "#0D1627"},
                            {"range": [50, 75], "color": "#1E293B"},
                            {"range": [75, 100], "color": "#0F2B1A"},
                        ],
                        "threshold": {
                            "line": {"color": color, "width": 3},
                            "thickness": 0.85, "value": conf
                        }
                    }
                ))
                fig_gauge.update_layout(
                    paper_bgcolor="#060B18", height=300,
                    margin=dict(l=20, r=20, t=40, b=10)
                )
                st.plotly_chart(fig_gauge, use_container_width=True)

                st.markdown(f"""
                <div class='gauge-wrap'>
                  <div class='pred-label'>PREDICTED SPECIES</div>
                  <div class='pred-species'>{sp}</div>
                  <div style='font-size:0.8rem; color:#64748B; margin-top:8px'>
                    Model: {model_choice}
                  </div>
                </div>
                """, unsafe_allow_html=True)

                # Top-3 probabilities
                st.markdown("**Top-3 Predictions**")
                for item in result.get("top_3", []):
                    bar_w = int(item["confidence"])
                    c = P["SPECIES_COLORS"].get(item["species"], "#888")
                    st.markdown(f"""
                    <div style='margin-bottom:8px'>
                      <div style='display:flex; justify-content:space-between;
                                  font-size:0.82rem; color:#E2E8F0; margin-bottom:3px'>
                        <span>{item["species"]}</span>
                        <span style='font-family:JetBrains Mono; color:{c}'>{item["confidence"]:.1f}%</span>
                      </div>
                      <div style='background:#1E293B; border-radius:999px; height:6px'>
                        <div style='width:{bar_w}%; background:{c}; border-radius:999px; height:6px'></div>
                      </div>
                    </div>
                    """, unsafe_allow_html=True)

                # Risk badge for venomous
                if venomous == 1 and sp == "Snake":
                    st.error("⚠️ High-risk specimen — venomous snake detected. Handle with extreme caution.")
                else:
                    st.success(f"✅ Classification complete — {sp} identified with {conf:.1f}% confidence.")
            else:
                st.error(f"Prediction failed: {result.get('error', 'Unknown error')}")
        else:
            st.markdown("""
            <div style='text-align:center; padding:60px 20px; color:#64748B'>
              <div style='font-size:4rem; margin-bottom:16px'>🦎</div>
              <div style='font-size:1rem; font-weight:600; color:#E2E8F0; margin-bottom:8px'>
                Ready for Classification
              </div>
              <div style='font-size:0.85rem; line-height:1.6'>
                Fill in the morphological and environmental<br>
                attributes and click <b style='color:#00FFB3'>Predict Species</b>
              </div>
            </div>
            """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 3 — INSIGHTS
# ═══════════════════════════════════════════════════════════════════════════
with tabs[2]:
    st.markdown("<div class='section-header'>💡 Auto-Generated Intelligence Insights</div>", unsafe_allow_html=True)

    # Get feature importances from best model
    best_res = P["results"].get(P["best_name"], {})
    fi = best_res.get("feature_importances", [])
    feat_names = P["prep"].get_feature_names()
    fi_dict = {}
    if len(fi) > 0 and len(feat_names) > 0:
        for name, val in zip(feat_names, fi):
            fi_dict[name] = float(val)

    insights = P["insights_fn"](P["df"], fi_dict)

    col_ins1, col_ins2 = st.columns(2)
    for i, ins in enumerate(insights):
        col = col_ins1 if i % 2 == 0 else col_ins2
        css_extra = ""
        if ins["type"] == "danger":
            css_extra = "insight-danger"
        elif ins["type"] == "warning":
            css_extra = "insight-warning"
        elif ins["type"] == "success":
            css_extra = "insight-success"

        col.markdown(f"""
        <div class='insight-card {css_extra}'>
          <div class='insight-icon'>{ins["icon"]}</div>
          <div>
            <div class='insight-title'>{ins["title"]}</div>
            <div class='insight-text'>{ins["text"]}</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    # Statistical summary table
    st.markdown("<div class='section-header'>📋 Statistical Summary</div>", unsafe_allow_html=True)
    stats_df = P["df"].groupby("species").agg(
        Count=("species", "count"),
        Avg_Length=("body_length_cm", "mean"),
        Avg_Weight=("weight_kg", "mean"),
        Avg_Temp=("habitat_temp_c", "mean"),
        Avg_Humidity=("humidity_pref", "mean"),
        Venomous_Rate=("venomous", "mean"),
    ).round(2).reset_index()
    stats_df["Venomous_Rate"] = (stats_df["Venomous_Rate"] * 100).round(1).astype(str) + "%"
    st.dataframe(
        stats_df.style.background_gradient(subset=["Avg_Temp", "Avg_Length"],
                                            cmap="YlOrRd"),
        use_container_width=True, height=350
    )

    # Scatter: temp vs humidity coloured by species
    st.markdown("<div class='section-header'>🔬 Temperature vs Humidity — Species Clusters</div>",
                unsafe_allow_html=True)
    sample = P["df"].sample(min(600, len(P["df"])), random_state=7)
    colors_map = P["SPECIES_COLORS"]
    fig_scatter = px.scatter(
        sample, x="habitat_temp_c", y="humidity_pref",
        color="species",
        color_discrete_map=colors_map,
        size="body_length_cm", size_max=16,
        hover_data=["scale_texture", "color_pattern"],
        opacity=0.75,
    )
    fig_scatter.update_layout(
        paper_bgcolor="#060B18", plot_bgcolor="#060B18",
        xaxis=dict(color="#E2E8F0", gridcolor="#1E293B", title="Habitat Temp (°C)"),
        yaxis=dict(color="#E2E8F0", gridcolor="#1E293B", title="Humidity (%)"),
        legend=dict(font=dict(color="#E2E8F0"), bgcolor="#0D1627"),
        height=420, margin=dict(l=10, r=10, t=10, b=10)
    )
    st.plotly_chart(fig_scatter, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 4 — LIVE DATA
# ═══════════════════════════════════════════════════════════════════════════
with tabs[3]:
    from data_loader import fetch_live_weather

    st.markdown("<div class='section-header'>🌡️ Live Environmental Data</div>", unsafe_allow_html=True)
    st.caption("Real-time weather data relevant to reptile habitat monitoring.")

    weather = fetch_live_weather(city, api_key if api_key else "demo")

    col_w1, col_w2, col_w3 = st.columns([1, 1.4, 1])

    with col_w1:
        source_badge = "🟢 Live API" if weather["source"] == "live" else "🟡 Simulated"
        st.markdown(f"""
        <div class='weather-card'>
          <div class='weather-city'>{weather["city"]}</div>
          <div class='weather-temp'>{weather["temp"]}°C</div>
          <div class='weather-cond'>{weather["condition"]}</div>
          <div style='font-size:0.75rem; color:#64748B; margin-top:10px'>{source_badge}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class='kpi-grid' style='grid-template-columns:1fr 1fr; gap:10px'>
          <div class='kpi-card' style='padding:14px'>
            <div class='kpi-label'>Feels Like</div>
            <div class='kpi-value' style='font-size:1.4rem'>{weather["feels_like"]}°</div>
          </div>
          <div class='kpi-card' style='padding:14px'>
            <div class='kpi-label'>Humidity</div>
            <div class='kpi-value' style='font-size:1.4rem'>{weather["humidity"]}%</div>
          </div>
          <div class='kpi-card' style='padding:14px'>
            <div class='kpi-label'>Wind</div>
            <div class='kpi-value' style='font-size:1.4rem'>{weather["wind_speed"]}</div>
            <div class='kpi-sub'>m/s</div>
          </div>
          <div class='kpi-card' style='padding:14px'>
            <div class='kpi-label'>Pressure</div>
            <div class='kpi-value' style='font-size:1.4rem'>{weather["pressure"]}</div>
            <div class='kpi-sub'>hPa</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    with col_w2:
        # Simulated 24-hour temperature trend
        np.random.seed(int(time.time()) % 100)
        hours = list(range(24))
        base_t = weather["temp"]
        temps = [base_t + 5 * np.sin(np.pi * (h - 6) / 12) + np.random.normal(0, 0.8) for h in hours]
        humid = [weather["humidity"] + 10 * np.cos(np.pi * (h - 14) / 12) + np.random.normal(0, 2) for h in hours]

        fig_live = make_subplots(rows=2, cols=1, shared_xaxes=True,
                                  vertical_spacing=0.08,
                                  subplot_titles=["Temperature (°C)", "Humidity (%)"])
        fig_live.add_trace(go.Scatter(
            x=hours, y=temps,
            fill="tozeroy", fillcolor="rgba(0,255,179,0.08)",
            line=dict(color="#00FFB3", width=2.5),
            name="Temp"
        ), row=1, col=1)
        fig_live.add_trace(go.Scatter(
            x=hours, y=humid,
            fill="tozeroy", fillcolor="rgba(59,130,246,0.08)",
            line=dict(color="#3B82F6", width=2.5),
            name="Humidity"
        ), row=2, col=1)
        fig_live.update_layout(
            paper_bgcolor="#060B18", plot_bgcolor="#060B18",
            xaxis2=dict(color="#E2E8F0", gridcolor="#1E293B", title="Hour"),
            yaxis=dict(color="#E2E8F0", gridcolor="#1E293B"),
            yaxis2=dict(color="#E2E8F0", gridcolor="#1E293B"),
            showlegend=False, height=380,
            margin=dict(l=10, r=10, t=30, b=10),
            font=dict(color="#E2E8F0")
        )
        st.plotly_chart(fig_live, use_container_width=True)

    with col_w3:
        # Active species by current temperature
        current_temp = weather["temp"]
        st.markdown("**🦎 Active Species at Current Temp**")
        species_temp_ranges = {
            "Chameleon": (24, 30), "Crocodile_Alligator": (25, 35),
            "Frog": (15, 25), "Gecko": (26, 32), "Iguana": (28, 38),
            "Lizard": (22, 35), "Salamander": (10, 22), "Snake": (20, 38),
            "Toad": (12, 28), "Turtle_Tortoise": (18, 30)
        }
        for sp, (lo, hi) in species_temp_ranges.items():
            active = lo <= current_temp <= hi
            badge = f"<span style='color:#00FFB3; font-size:0.7rem'>● Active</span>" if active else \
                    f"<span style='color:#64748B; font-size:0.7rem'>○ Inactive</span>"
            st.markdown(f"""
            <div style='display:flex; justify-content:space-between; padding:5px 0;
                        border-bottom:1px solid #1E293B; font-size:0.83rem;'>
              <span style='color:#E2E8F0'>{sp}</span>
              <span>{badge} {lo}–{hi}°</span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown(f"""
        <div style='margin-top:14px; padding:12px; background:rgba(0,255,179,0.08);
                    border:1px solid rgba(0,255,179,0.2); border-radius:10px;
                    font-size:0.8rem; color:#E2E8F0'>
          🌡️ Current: <b style='color:#00FFB3'>{current_temp}°C</b> in {city}<br>
          Species active at this temperature are highlighted.
        </div>
        """, unsafe_allow_html=True)

    if auto_refresh:
        time.sleep(30)
        st.rerun()

    if st.button("🔄 Refresh Weather Data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()


# ═══════════════════════════════════════════════════════════════════════════
# TAB 5 — MODEL PERFORMANCE
# ═══════════════════════════════════════════════════════════════════════════
with tabs[4]:
    st.markdown("<div class='section-header'>🏆 Model Comparison & Performance</div>", unsafe_allow_html=True)

    # Summary table
    comp_df = P["comp_df"]
    st.dataframe(comp_df, use_container_width=True, height=220)

    # CV scores bar chart
    col_cv1, col_cv2 = st.columns([1.3, 1])

    with col_cv1:
        st.markdown("<div class='section-header'>Cross-Validation Accuracy</div>", unsafe_allow_html=True)
        cv_data = []
        for name, res in P["results"].items():
            if "cv_mean" in res:
                cv_data.append({
                    "Model": name,
                    "CV Accuracy": res["cv_mean"] * 100,
                    "Std": res["cv_std"] * 100
                })
        cv_df = pd.DataFrame(cv_data)
        best_idx = cv_df["CV Accuracy"].idxmax()

        colors_cv = ["#00FFB3" if i == best_idx else "#3B82F6" for i in range(len(cv_df))]
        fig_cv = go.Figure()
        fig_cv.add_trace(go.Bar(
            x=cv_df["Model"], y=cv_df["CV Accuracy"],
            marker_color=colors_cv,
            error_y=dict(type="data", array=cv_df["Std"].tolist(),
                         color="#64748B", thickness=1.5, width=6),
            text=[f"{v:.2f}%" for v in cv_df["CV Accuracy"]],
            textposition="outside",
            textfont=dict(color="#E2E8F0", size=11)
        ))
        fig_cv.update_layout(
            paper_bgcolor="#060B18", plot_bgcolor="#060B18",
            xaxis=dict(color="#E2E8F0", tickangle=-15),
            yaxis=dict(color="#E2E8F0", gridcolor="#1E293B",
                       title="Accuracy (%)", range=[0, 105]),
            margin=dict(l=10, r=10, t=10, b=60), height=340,
            showlegend=False
        )
        st.plotly_chart(fig_cv, use_container_width=True)

    with col_cv2:
        st.markdown("<div class='section-header'>Best Model Metrics</div>", unsafe_allow_html=True)
        m = P["metrics"]
        metrics_data = {
            "Accuracy": m["accuracy"] * 100,
            "Precision (Macro)": m["precision_macro"] * 100,
            "Recall (Macro)": m["recall_macro"] * 100,
            "F1-Score (Macro)": m["f1_macro"] * 100,
        }
        for label, val in metrics_data.items():
            c = "#00FFB3" if val >= 80 else "#F59E0B" if val >= 65 else "#EF4444"
            st.markdown(f"""
            <div style='margin-bottom:14px'>
              <div style='display:flex; justify-content:space-between; margin-bottom:4px'>
                <span style='font-size:0.85rem; color:#E2E8F0'>{label}</span>
                <span style='font-family:JetBrains Mono; font-size:0.85rem; color:{c}'>{val:.2f}%</span>
              </div>
              <div style='background:#1E293B; border-radius:999px; height:8px'>
                <div style='width:{val}%; background:linear-gradient(90deg,{c}99,{c});
                            border-radius:999px; height:8px; transition:width 1s'></div>
              </div>
            </div>
            """, unsafe_allow_html=True)

    # Confusion matrix
    st.markdown("<div class='section-header'>Confusion Matrix</div>", unsafe_allow_html=True)
    fig_cm = P["plot_cm"](P["y_test"], P["best_model"].predict(P["X_test"]), P["classes"])
    st.plotly_chart(fig_cm, use_container_width=True)

    # Feature importance
    col_fi1, col_fi2 = st.columns([1, 1])
    with col_fi1:
        best_res = P["results"].get(P["best_name"], {})
        fi = best_res.get("feature_importances", [])
        if len(fi) > 0:
            st.markdown("<div class='section-header'>Feature Importance</div>", unsafe_allow_html=True)
            fig_fi = P["plot_fi"](fi, P["prep"].get_feature_names(), top_n=12, model_name=P["best_name"])
            st.plotly_chart(fig_fi, use_container_width=True)

    with col_fi2:
        st.markdown("<div class='section-header'>Per-Class Metrics</div>", unsafe_allow_html=True)
        fig_pcm = P["plot_pcm"](P["metrics"]["report"], P["classes"])
        st.plotly_chart(fig_pcm, use_container_width=True)

    # ROC curves
    st.markdown("<div class='section-header'>ROC Curves</div>", unsafe_allow_html=True)
    fig_roc = P["plot_roc"](P["best_model"], P["X_test"], P["y_test"],
                             P["classes"], len(P["classes"]))
    st.plotly_chart(fig_roc, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 6 — FORECASTING
# ═══════════════════════════════════════════════════════════════════════════
with tabs[5]:
    st.markdown("<div class='section-header'>📈 Species Sighting Forecast</div>", unsafe_allow_html=True)

    col_fc1, col_fc2 = st.columns([1, 3])
    with col_fc1:
        forecast_species = st.selectbox("Select Species", P["SPECIES"])
        forecast_days = st.slider("Forecast Horizon (days)", 7, 90, 30)
        st.caption("Forecasting is based on seasonal trends + historical sighting patterns.")

    with col_fc2:
        from data_loader import generate_time_series
        ts = generate_time_series(forecast_species, days=365)

        # Simple moving average + noise forecast
        window = 14
        ts["ma"] = ts["y"].rolling(window, min_periods=1).mean()

        # Build forecast
        last_date = ts["ds"].max()
        forecast_dates = [last_date + pd.Timedelta(days=i+1) for i in range(forecast_days)]
        trend_val = float(ts["y"].iloc[-window:].mean())
        forecast_vals = []
        for i, d in enumerate(forecast_dates):
            seasonal = 15 * np.sin(2 * np.pi * (d.timetuple().tm_yday + i) / 365)
            noise = np.random.normal(0, 4)
            forecast_vals.append(max(0, trend_val + 0.02 * i + seasonal + noise))

        ci_upper = [v + 8 + i * 0.2 for i, v in enumerate(forecast_vals)]
        ci_lower = [max(0, v - 8 - i * 0.2) for i, v in enumerate(forecast_vals)]

        fig_ts = go.Figure()

        # Historical
        fig_ts.add_trace(go.Scatter(
            x=ts["ds"], y=ts["y"],
            name="Historical Sightings",
            line=dict(color="#3B82F6", width=1.5),
            opacity=0.7
        ))
        fig_ts.add_trace(go.Scatter(
            x=ts["ds"], y=ts["ma"],
            name="14-day Moving Avg",
            line=dict(color="#00FFB3", width=2.5),
        ))

        # Forecast + CI
        fig_ts.add_trace(go.Scatter(
            x=forecast_dates + forecast_dates[::-1],
            y=ci_upper + ci_lower[::-1],
            fill="toself",
            fillcolor="rgba(245,158,11,0.1)",
            line=dict(color="rgba(0,0,0,0)"),
            name="Confidence Interval",
            showlegend=True
        ))
        fig_ts.add_trace(go.Scatter(
            x=forecast_dates, y=forecast_vals,
            name=f"{forecast_days}-day Forecast",
            line=dict(color="#F59E0B", width=2.5, dash="dash"),
        ))

        fig_ts.update_layout(
            paper_bgcolor="#060B18", plot_bgcolor="#060B18",
            xaxis=dict(color="#E2E8F0", gridcolor="#1E293B", title="Date"),
            yaxis=dict(color="#E2E8F0", gridcolor="#1E293B", title="Daily Sightings"),
            legend=dict(font=dict(color="#E2E8F0"), bgcolor="#0D1627"),
            height=420, margin=dict(l=10, r=10, t=20, b=30),
        )
        fig_ts.add_shape(
            type="line",
            x0=last_date,
            x1=last_date,
            y0=0,
            y1=1,
            xref="x",
            yref="paper",
            line=dict(color="#64748B", dash="dot"),
        )
        fig_ts.add_annotation(
            x=last_date,
            y=1,
            xref="x",
            yref="paper",
            text="Forecast Start",
            showarrow=False,
            yshift=10,
            font=dict(color="#64748B", size=11),
        )
        st.plotly_chart(fig_ts, use_container_width=True)

        # Forecast KPIs
        avg_f = np.mean(forecast_vals)
        peak_f = max(forecast_vals)
        trend_dir = "📈 Upward" if forecast_vals[-1] > forecast_vals[0] else "📉 Downward"
        col_f1, col_f2, col_f3 = st.columns(3)
        col_f1.metric("Avg Daily Sightings (Forecast)", f"{avg_f:.1f}")
        col_f2.metric("Peak Forecast", f"{peak_f:.0f}")
        col_f3.metric("Trend Direction", trend_dir)

        # Monthly heatmap of historical sightings
        st.markdown("<div class='section-header'>Monthly Sighting Heatmap</div>", unsafe_allow_html=True)
        ts["month"] = ts["ds"].dt.month_name().str[:3]
        ts["week"] = ts["ds"].dt.isocalendar().week.astype(int)
        monthly = ts.groupby("month")["y"].sum().reset_index()
        month_order = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
        monthly["month"] = pd.Categorical(monthly["month"], categories=month_order, ordered=True)
        monthly = monthly.sort_values("month")

        fig_month = go.Figure(go.Bar(
            x=monthly["month"], y=monthly["y"],
            marker=dict(
                color=monthly["y"],
                colorscale=[[0,"#001F5B"],[0.5,"#0066CC"],[1,"#00FFB3"]],
                showscale=False
            ),
            text=monthly["y"], textposition="outside",
            textfont=dict(color="#E2E8F0", size=10)
        ))
        fig_month.update_layout(
            paper_bgcolor="#060B18", plot_bgcolor="#060B18",
            xaxis=dict(color="#E2E8F0"),
            yaxis=dict(color="#E2E8F0", gridcolor="#1E293B", title="Total Sightings"),
            margin=dict(l=10, r=10, t=10, b=10), height=260,
            showlegend=False
        )
        st.plotly_chart(fig_month, use_container_width=True)

    # Download report
    st.markdown("---")
    report_df = pd.DataFrame({
        "Date": [str(d.date()) for d in forecast_dates],
        "Forecast_Sightings": [round(v, 1) for v in forecast_vals],
        "CI_Lower": [round(v, 1) for v in ci_lower],
        "CI_Upper": [round(v, 1) for v in ci_upper],
    })
    csv_report = report_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        f"⬇️ Download {forecast_species} Forecast (CSV)",
        csv_report,
        f"{forecast_species}_forecast.csv",
        "text/csv"
    )

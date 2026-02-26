"""
app.py — Professional Streamlit UI (Drop-in)
--------------------------------------------
Improvements included:
1) Clickable + colorful navigation tiles (real "buttons" that switch pages)
2) KPI cards with strong contrast + professional layout
3) Keeps UI separate from pipeline code (optional pipeline runner supported)

Notes:
- This UI will work even if you don't have a saved model yet.
- If you later save `artifacts/best_model.pkl` + `artifacts/model_metadata.json`,
  you can wire the What-If page to use your true best model.

Run:
  streamlit run app.py
"""

import os
import json
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple, Any

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ------------------------------------------------------------
# OPTIONAL: Import your pipeline (keep separate from UI)
# ------------------------------------------------------------
PIPELINE_AVAILABLE = False
try:
    import pipeline_obesity  # your file: pipeline_obesity.py
    PIPELINE_AVAILABLE = hasattr(pipeline_obesity, "run_pipeline")
except Exception:
    PIPELINE_AVAILABLE = False


# ============================================================
# Config
# ============================================================
@dataclass
class AppConfig:
    default_data_path: str = "/Users/doreennoldajehu-appiah/Desktop/4TH_PAPER_2026/Data_Study_MetalsDor.csv"
    default_out_dir: str = "/Users/doreennoldajehu-appiah/Desktop/4TH_PAPER_2026"

    id_col: str = "DrEOG_ID"
    target_col: str = "OBESITY_CrudePrev"

    # Coordinates (UTM preferred)
    x_utm: str = "X_UTM"
    y_utm: str = "Y_UTM"
    lat: str = "Lat"
    lon: str = "Long"

    # Output folder conventions
    figures_dir: str = "figures"
    summary_all_csv: str = "model_summary_ALL.csv"
    summary_sklearn_csv: str = "model_summary_sklearn.csv"
    preds_csv: str = "cv_predictions_sklearn.csv"

    # Optional model artifacts (recommended if you want true What-If)
    artifacts_dir: str = "artifacts"
    best_model_pkl: str = "best_model.pkl"
    model_metadata_json: str = "model_metadata.json"


CFG = AppConfig()

BASE_FEATURES = [
    "Home_Value_on_Zillow__",
    "Taxable_Home_value",
    "Year_House_built",
    "Pb", "Cd", "Zn", "Se", "Cu",
    "Percent_Soil_Clay",
    "Percent_Soil_ Silt",   # your column has this space
    "Percent_Soil_Sand",
    "Soil_pH",
    "soil_organic_matter",
    "Distance_to_Airport_in_Meters",
    "Distance_to_Nearest_Street__in_Meters",
    "Distance_to_Major_Roads_in_meters",
    "Population_Density__per_sq__mile_",
    "Proportion_White",
    "Proportion_Black",
    "Proportion_American_Indian",
    "Proportion_Hispanic_or_Latino",
    "Existing_Vegetation_Type_2010",
    "Soil_Symbol",
]


# ============================================================
# Page setup + UI styling
# ============================================================
st.set_page_config(
    page_title="Census-Tract Obesity Prediction",
    page_icon="🧭",
    layout="wide",
)

CUSTOM_CSS = """
<style>

/* =========================================================
   BACKGROUND
========================================================= */
[data-testid="stAppViewContainer"]{
  background:
    radial-gradient(1100px 700px at 18% 10%, rgba(239,68,68,0.14), transparent 55%),
    radial-gradient(1000px 650px at 80% 18%, rgba(56,189,248,0.14), transparent 55%),
    radial-gradient(900px 600px at 50% 90%, rgba(34,197,94,0.08), transparent 60%),
    linear-gradient(180deg, #0b1220 0%, #070b13 100%);
  color: #e5e7eb;
}

/* =========================================================
   SIDEBAR
========================================================= */
section[data-testid="stSidebar"]{
  background: linear-gradient(180deg, rgba(17,24,39,0.98), rgba(17,24,39,0.85));
  border-right: 1px solid rgba(255,255,255,0.06);
}
section[data-testid="stSidebar"] *{
  color: #e5e7eb;
}

/* =========================================================
   TYPOGRAPHY
========================================================= */
h1, h2, h3{
  letter-spacing: -0.02em;
}

.small-muted{
  color: rgba(229,231,235,0.75);
  font-size: 0.95rem;
}

.chip{
  display:inline-block;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 0.78rem;
  border: 1px solid rgba(255,255,255,0.12);
  background: rgba(255,255,255,0.06);
  color: rgba(229,231,235,0.84);
  margin-right: 6px;
}

/* =========================================================
   KPI CARDS (PROFESSIONAL + HIGH CONTRAST)
========================================================= */
.card{
  background: rgba(255,255,255,0.08);
  border: 1px solid rgba(255,255,255,0.14);
  border-radius: 20px;
  padding: 18px 18px;
  box-shadow: 0 14px 40px rgba(0,0,0,0.28);
  transition: transform 0.08s ease;
}

.card:hover{
  transform: translateY(-2px);
}

.card-title{
  font-size: 0.92rem;
  font-weight: 700;
  color: rgba(229,231,235,0.78);
  margin-bottom: 6px;
}

.card-value{
  font-size: 1.85rem;   
  font-weight: 900;
  color: rgba(255,255,255,0.96);
  line-height: 1.05;
}

.card-foot{
  font-size: 0.86rem;
  color: rgba(229,231,235,0.65);
  margin-top: 8px;
}

/* =========================================================
   PRIMARY BUTTON
========================================================= */
div.stButton > button{
  background: linear-gradient(90deg, #ef4444, #f97316);
  border: 0 !important;
  color: white !important;
  font-weight: 900 !important;
  border-radius: 14px !important;
  padding: 0.65rem 1rem !important;
  transition: transform .10s ease, filter .10s ease;
}

div.stButton > button:hover{
  filter: brightness(1.08);
  transform: translateY(-1px);
}

/* =========================================================
   CLICKABLE NAVIGATION TILES
========================================================= */
.tile-btn > button{
  width: 100%;
  text-align: left;
  background: rgba(255,255,255,0.06) !important;
  border: 1px solid rgba(255,255,255,0.14) !important;
  border-radius: 18px !important;
  padding: 16px 16px !important;
  color: rgba(255,255,255,0.92) !important;
  font-weight: 900 !important;
  box-shadow: 0 12px 34px rgba(0,0,0,0.25);
  transition: transform .12s ease, filter .12s ease, border-color .12s ease;
  white-space: normal !important;
  line-height: 1.2;
}

.tile-btn > button:hover{
  transform: translateY(-3px);
  filter: brightness(1.08);
  border-color: rgba(255,255,255,0.28) !important;
}

/* Subtitle inside tile */
.tile-sub{
  display:block;
  font-weight:700;
  opacity:0.85;
  margin-top:6px;
  font-size:0.88rem;
}

/* Color Accents */
.tile-red  > button{ background: linear-gradient(135deg, rgba(239,68,68,0.25), rgba(255,255,255,0.05)) !important; }
.tile-blue > button{ background: linear-gradient(135deg, rgba(56,189,248,0.25), rgba(255,255,255,0.05)) !important; }
.tile-green> button{ background: linear-gradient(135deg, rgba(34,197,94,0.22), rgba(255,255,255,0.05)) !important; }
.tile-amber> button{ background: linear-gradient(135deg, rgba(245,158,11,0.25), rgba(255,255,255,0.05)) !important; }

/* =========================================================
   PLOT CONTAINERS
========================================================= */
.plot-frame{
  background: rgba(255,255,255,0.04);
  border: 1px solid rgba(255,255,255,0.10);
  border-radius: 16px;
  padding: 10px;
}

</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

/* Make these three specific buttons look like colorful tiles */
button[aria-label="🗺️ Spatial blocks"]{
  width: 100% !important;
  text-align: left !important;
  background: linear-gradient(135deg, rgba(56,189,248,0.28), rgba(255,255,255,0.06)) !important;
  border: 1px solid rgba(255,255,255,0.18) !important;
  border-radius: 18px !important;
  padding: 16px 16px !important;
  font-weight: 900 !important;
  box-shadow: 0 12px 34px rgba(0,0,0,0.25) !important;
}

button[aria-label="📊 Model performance"]{
  width: 100% !important;
  text-align: left !important;
  background: linear-gradient(135deg, rgba(245,158,11,0.30), rgba(255,255,255,0.06)) !important;
  border: 1px solid rgba(255,255,255,0.18) !important;
  border-radius: 18px !important;
  padding: 16px 16px !important;
  font-weight: 900 !important;
  box-shadow: 0 12px 34px rgba(0,0,0,0.25) !important;
}

button[aria-label="🎛️ What-if simulator"]{
  width: 100% !important;
  text-align: left !important;
  background: linear-gradient(135deg, rgba(34,197,94,0.26), rgba(255,255,255,0.06)) !important;
  border: 1px solid rgba(255,255,255,0.18) !important;
  border-radius: 18px !important;
  padding: 16px 16px !important;
  font-weight: 900 !important;
  box-shadow: 0 12px 34px rgba(0,0,0,0.25) !important;
}

/* Hover effect */
button[aria-label="🗺️ Spatial blocks"]:hover,
button[aria-label="📊 Model performance"]:hover,
button[aria-label="🎛️ What-if simulator"]:hover{
  transform: translateY(-2px);
  filter: brightness(1.08);
  border-color: rgba(255,255,255,0.30) !important;
}


# ============================================================
# Helper functions
# ============================================================
def first_existing_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


@st.cache_data(show_spinner=False)
def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def metric_card(title: str, value: str, foot: str = "") -> None:
    st.markdown(
        f"""
        <div class="card">
          <div class="card-title">{title}</div>
          <div class="card-value">{value}</div>
          <div class="card-foot">{foot}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def load_pipeline_outputs(out_dir: str) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    summary = None
    preds = None

    p_all = os.path.join(out_dir, CFG.summary_all_csv)
    p_skl = os.path.join(out_dir, CFG.summary_sklearn_csv)
    p_pred = os.path.join(out_dir, CFG.preds_csv)

    if os.path.exists(p_all):
        summary = pd.read_csv(p_all)
    elif os.path.exists(p_skl):
        summary = pd.read_csv(p_skl)

    if os.path.exists(p_pred):
        preds = pd.read_csv(p_pred)

    return summary, preds


# ============================================================
# Navigation state (so icon buttons can switch pages)
# ============================================================
NAV_PAGES = [
    "Overview",
    "Data & Spatial Blocks",
    "Model Performance",
    "Predictions & Errors",
    "What-If Simulator",
    "All Saved Figures",
]
if "page" not in st.session_state:
    st.session_state.page = "Overview"


# ============================================================
# Sidebar: inputs + nav + actions
# ============================================================
st.sidebar.markdown("## 🧭 Obesity Prediction")

data_path = st.sidebar.text_input("Data CSV path", CFG.default_data_path)
out_dir = st.sidebar.text_input("Output folder (pipeline writes here)", CFG.default_out_dir)

drop_soil_symbol = st.sidebar.checkbox("Drop Soil_Symbol (optional)", value=True)

st.sidebar.markdown("---")
st.sidebar.markdown("### Navigation")
st.session_state.page = st.sidebar.radio(
    "Go to",
    NAV_PAGES,
    index=NAV_PAGES.index(st.session_state.page),
    label_visibility="collapsed",
)
page = st.session_state.page

st.sidebar.markdown("---")
run_clicked = st.sidebar.button("🚀 Run / Re-run pipeline", use_container_width=True)
refresh_clicked = st.sidebar.button("🔄 Refresh dashboard", use_container_width=True)

if run_clicked:
    if PIPELINE_AVAILABLE:
        with st.spinner("Running pipeline..."):
            pipeline_obesity.run_pipeline(data_path=data_path, out_dir=out_dir)
        st.success("Pipeline complete.")
    else:
        st.warning("pipeline_obesity.run_pipeline() not found. Add pipeline_obesity.py with run_pipeline().")

# ============================================================
# Session state: load data + outputs
# ============================================================
if "df" not in st.session_state:
    st.session_state.df = None
if "summary" not in st.session_state:
    st.session_state.summary = None
if "preds" not in st.session_state:
    st.session_state.preds = None
if "xcol" not in st.session_state:
    st.session_state.xcol = None
if "ycol" not in st.session_state:
    st.session_state.ycol = None
if "feature_cols" not in st.session_state:
    st.session_state.feature_cols = []


def refresh() -> None:
    df = load_data(data_path)

    xcol = first_existing_col(df, [CFG.x_utm, CFG.lon, "Longitude", "lon"])
    ycol = first_existing_col(df, [CFG.y_utm, CFG.lat, "Latitude", "lat"])

    # features present
    feature_cols = [c for c in BASE_FEATURES if c in df.columns]
    if drop_soil_symbol and "Soil_Symbol" in feature_cols:
        feature_cols = [c for c in feature_cols if c != "Soil_Symbol"]

    summary, preds = load_pipeline_outputs(out_dir)

    st.session_state.df = df
    st.session_state.summary = summary
    st.session_state.preds = preds
        # --- continue from here (still inside refresh()) ---

    # Coordinates (choose UTM first, else Lat/Long)
    st.session_state.xcol = first_existing_col(df, [CFG.x_utm, CFG.lon, "Longitude", "lon"])
    st.session_state.ycol = first_existing_col(df, [CFG.y_utm, CFG.lat, "Latitude", "lat"])

    # Features available in this dataset
    feature_cols = [c for c in CFG.base_features if c in df.columns]
    if drop_soil_symbol and "Soil_Symbol" in feature_cols:
        feature_cols = [c for c in feature_cols if c != "Soil_Symbol"]

    # Categorical columns used by the fallback What-If model
    cat_cols = []
    for c in ["Existing_Vegetation_Type_2010", "Soil_Symbol"]:
        if c in feature_cols:
            cat_cols.append(c)
    if drop_soil_symbol and "Soil_Symbol" in cat_cols:
        cat_cols = [c for c in cat_cols if c != "Soil_Symbol"]

    st.session_state.feature_cols = feature_cols
    st.session_state.cat_cols = cat_cols

    # Fit fallback What-If model (fast, numpy only)
    # Note: for *true* what-if using your best trained model, save/load best_model.pkl from pipeline.
    df_fit = df.dropna(subset=[CFG.target_col]).copy()
    st.session_state.ridge_model = ridge_fit_predict(
        df=df_fit,
        feature_cols=feature_cols,
        target_col=CFG.target_col,
        categorical_cols=cat_cols,
        lam=10.0,
    )

    # Optional: spatial blocks (if coords exist)
    blocks = None
    if st.session_state.xcol and st.session_state.ycol:
        blocks = build_spatial_blocks_kmeans(
            df,
            st.session_state.xcol,
            st.session_state.ycol,
            n_blocks=15,
            seed=42
        )
    st.session_state.blocks = blocks


# ============================================================
# Trigger refresh (if needed)
# ============================================================
if run_clicked or st.session_state.df is None:
    with st.spinner("Loading data and preparing dashboard..."):
        refresh()

# Pull state into local vars
df = st.session_state.df
summary = st.session_state.summary
preds = st.session_state.preds
xcol = st.session_state.xcol
ycol = st.session_state.ycol
blocks = st.session_state.blocks
ridge_model = st.session_state.ridge_model
feature_cols = st.session_state.feature_cols
cat_cols = st.session_state.cat_cols


# ============================================================
# Navigation state (clickable tiles + sidebar sync)
# ============================================================
NAV_PAGES = [
    "Overview",
    "Data & Spatial Blocks",
    "Model Performance",
    "Predictions & Errors",
    "What-If Simulator",
    "All Saved Figures",
]

if "page" not in st.session_state:
    st.session_state.page = "Overview"

st.sidebar.markdown("---")
st.sidebar.markdown("### Navigation")

# Keep sidebar navigation (for accessibility), but page can also be set by tiles
st.session_state.page = st.sidebar.radio(
    "Go to",
    NAV_PAGES,
    index=NAV_PAGES.index(st.session_state.page),
    label_visibility="collapsed",
)

page = st.session_state.page


# ============================================================
# Header
# ============================================================
st.markdown("# Predicting Census-Tract Obesity Prevalence")
st.markdown(
    '<div class="small-muted">Scale-aware spatial validation • model comparison • interactive what-if exploration</div>',
    unsafe_allow_html=True
)
st.markdown("---")


# ============================================================
# KPI extraction helper (from summary)
# ============================================================
def get_best_metrics(summary_df: Optional[pd.DataFrame]) -> Dict[str, str]:
    out = {"model": "—", "rmse": "—", "mae": "—", "r2": "—"}
    if summary_df is None or len(summary_df) == 0:
        return out

    s = summary_df.copy()

    # normalize common column names
    if "RMSE_mean" in s.columns:
        s["RMSE_mean"] = pd.to_numeric(s["RMSE_mean"], errors="coerce")
    if "MAE_mean" in s.columns:
        s["MAE_mean"] = pd.to_numeric(s["MAE_mean"], errors="coerce")
    if "R2_mean" in s.columns:
        s["R2_mean"] = pd.to_numeric(s["R2_mean"], errors="coerce")

    # sort by RMSE if available
    if "RMSE_mean" in s.columns:
        s = s.sort_values("RMSE_mean", ascending=True)

    if "model" in s.columns and len(s) > 0:
        out["model"] = str(s.iloc[0]["model"])
    if "RMSE_mean" in s.columns and len(s) > 0 and pd.notna(s.iloc[0]["RMSE_mean"]):
        out["rmse"] = f"{float(s.iloc[0]['RMSE_mean']):.2f}"
    if "MAE_mean" in s.columns and len(s) > 0 and pd.notna(s.iloc[0]["MAE_mean"]):
        out["mae"] = f"{float(s.iloc[0]['MAE_mean']):.2f}"
    if "R2_mean" in s.columns and len(s) > 0 and pd.notna(s.iloc[0]["R2_mean"]):
        out["r2"] = f"{float(s.iloc[0]['R2_mean']):.3f}"

    return out


# ============================================================
# Pages
# ============================================================
if page == "Overview":
    # ---------- KPI row (now readable + professional) ----------
    best = get_best_metrics(summary)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        nice_metric_card("🏆 Best model", best["model"], "Lowest RMSE under spatial CV")
    with c2:
        nice_metric_card("📉 Best RMSE", best["rmse"], "Lower is better")
    with c3:
        nice_metric_card("📉 Best MAE", best["mae"], "Lower is better")
    with c4:
        nice_metric_card("📈 Best R²", best["r2"], "Higher is better")

    st.markdown("")

    # ---------- Clickable colorful navigation tiles ----------
    st.markdown("### Quick actions")
a, b, c = st.columns(3)

with a:
    if st.button("🗺️ Spatial blocks", key="go_blocks", use_container_width=True):
        st.session_state.page = "Data & Spatial Blocks"
        st.rerun()

with b:
    if st.button("📊 Model performance", key="go_perf", use_container_width=True):
        st.session_state.page = "Model Performance"
        st.rerun()

with c:
    if st.button("🎛️ What-if simulator", key="go_whatif", use_container_width=True):
        st.session_state.page = "What-If Simulator"
        st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")

    # ---------- Snapshot ----------
    left, right = st.columns([1.2, 1])

    with left:
        st.markdown("### Data preview")
        st.dataframe(df.head(12), use_container_width=True)

    with right:
        st.markdown("### Outcome distribution")
        y = pd.to_numeric(df[CFG.target_col], errors="coerce").dropna()
        fig = px.histogram(y, nbins=25, title="")
        fig.update_layout(template="plotly_dark", height=360, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)


elif page == "Data & Spatial Blocks":
    st.markdown("## Data & Spatial Blocks")

    if xcol is None or ycol is None:
        st.warning("No coordinate columns found. Add X_UTM/Y_UTM (preferred) or Lat/Long to enable spatial plots.")
    else:
        dd = df.copy()
        if blocks is not None:
            dd["spatial_block"] = blocks.values

        tab1, tab2 = st.tabs(["Spatial blocks", "Outcome gradient"])

        with tab1:
            fig = px.scatter(
                dd,
                x=xcol, y=ycol,
                color="spatial_block" if "spatial_block" in dd.columns else None,
                hover_data=[CFG.id_col] if CFG.id_col in dd.columns else None,
                title="Points colored by spatial block",
            )
            fig.update_layout(template="plotly_dark", height=650, margin=dict(l=20, r=20, t=60, b=20))
            st.plotly_chart(fig, use_container_width=True)

        with tab2:
            fig = px.scatter(
                dd,
                x=xcol, y=ycol,
                color=CFG.target_col,
                color_continuous_scale="Viridis",
                hover_data=[CFG.id_col] if CFG.id_col in dd.columns else None,
                title="Points colored by obesity prevalence",
            )
            fig.update_layout(template="plotly_dark", height=650, margin=dict(l=20, r=20, t=60, b=20))
            st.plotly_chart(fig, use_container_width=True)


elif page == "Model Performance":
    st.markdown("## Model Performance")

    if summary is None:
        st.info("No model summary found in the output folder yet.")
    else:
        s = summary.copy()
        for col in ["RMSE_mean", "MAE_mean", "R2_mean"]:
            if col in s.columns:
                s[col] = pd.to_numeric(s[col], errors="coerce")

        st.dataframe(s, use_container_width=True)

        c1, c2 = st.columns([1.2, 1])

        with c1:
            if "model" in s.columns and "RMSE_mean" in s.columns:
                ss = s.dropna(subset=["RMSE_mean"]).sort_values("RMSE_mean", ascending=True)
                fig = px.bar(ss, x="model", y="RMSE_mean", title="RMSE ranking (spatial CV)")
                fig.update_layout(template="plotly_dark", height=460, margin=dict(l=20, r=20, t=60, b=20))
                fig.update_xaxes(tickangle=35)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("Expected columns: model, RMSE_mean")

        with c2:
            if all(c in s.columns for c in ["MAE_mean", "R2_mean", "model"]):
                ss = s.dropna(subset=["MAE_mean", "R2_mean"])
                fig = px.scatter(ss, x="MAE_mean", y="R2_mean", text="model", title="MAE vs R² (spatial CV)")
                fig.update_traces(textposition="top center")
                fig.update_layout(template="plotly_dark", height=460, margin=dict(l=20, r=20, t=60, b=20))
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("Expected columns: model, MAE_mean, R2_mean")


elif page == "Predictions & Errors":
    st.markdown("## Predictions & Errors")

    if preds is None:
        st.info("No CV prediction file found in the output folder yet.")
    else:
        p = preds.copy()
        p["y_true"] = pd.to_numeric(p["y_true"], errors="coerce")
        p["y_pred"] = pd.to_numeric(p["y_pred"], errors="coerce")
        p = p.dropna(subset=["y_true", "y_pred"])
        p["error"] = p["y_pred"] - p["y_true"]
        p["abs_error"] = p["error"].abs()

        left, right = st.columns(2)

        with left:
            fig = px.scatter(
                p, x="y_true", y="y_pred",
                color="model" if "model" in p.columns else None,
                title="Predicted vs Observed",
            )
            lo = float(min(p["y_true"].min(), p["y_pred"].min()))
            hi = float(max(p["y_true"].max(), p["y_pred"].max()))
            fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Ideal", line=dict(dash="dash")))
            fig.update_layout(template="plotly_dark", height=560, margin=dict(l=20, r=20, t
                        fig.update_layout(
                template="plotly_dark",
                height=560,
                margin=dict(l=20, r=20, t=70, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(fig, use_container_width=True)

        with right:
            # -----------------------------
            # Error distribution histogram
            # -----------------------------
            fig = px.histogram(
                p,
                x="error",
                color="model" if "model" in p.columns else None,
                barmode="overlay",
                title="Prediction Error Distribution (y_pred − y_true)",
                opacity=0.75
            )

            fig.update_layout(
                template="plotly_dark",
                height=560,
                margin=dict(l=20, r=20, t=70, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )

            st.plotly_chart(fig, use_container_width=True)

        # -----------------------------
        # Largest Errors Table
        # -----------------------------
        st.markdown("### 🔍 Largest Absolute Errors")

        p["abs_error"] = p["error"].abs()

        display_cols = [
            c for c in [
                "model",
                CFG.id_col,
                "fold",
                "y_true",
                "y_pred",
                "error",
                "abs_error"
            ] if c in p.columns
        ]

        top_errors = (
            p.sort_values("abs_error", ascending=False)
             .head(25)[display_cols]
        )

        st.dataframe(top_errors, use_container_width=True)


# ============================================================
# ALL SAVED FIGURES PAGE
# ============================================================
elif page == "All Saved Figures":

    st.markdown("## 🖼️ All Saved Figures")

    fig_dir = os.path.join(out_dir, CFG.figures_dir)

    if not os.path.isdir(fig_dir):
        st.info(f"No figures folder found at: {fig_dir}")
    else:
        imgs = sorted([
            f for f in os.listdir(fig_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
        ])

        st.markdown(
            f"<span class='chip'>Folder</span> "
            f"<span class='chip'>{fig_dir}</span> "
            f"<span class='chip'>Images: {len(imgs)}</span>",
            unsafe_allow_html=True,
        )

        st.write("")

        if len(imgs) == 0:
            st.warning("No images found. Ensure your pipeline saves figures to the figures folder.")
        else:
            # Search bar
            search_query = st.text_input(
                "Search figure names",
                value="",
                placeholder="e.g., rmse, spatial, errors..."
            )

            filtered_imgs = imgs
            if search_query.strip():
                filtered_imgs = [
                    f for f in imgs
                    if search_query.lower() in f.lower()
                ]

            # Grid layout
            cols = st.columns(3)

            for i, name in enumerate(filtered_imgs):
                img_path = os.path.join(fig_dir, name)

                with cols[i % 3]:
                    st.markdown('<div class="card">', unsafe_allow_html=True)
                    st.markdown(f"**{name}**")
                    st.image(img_path, use_container_width=True)

                    with open(img_path, "rb") as f:
                        st.download_button(
                            label="⬇️ Download",
                            data=f,
                            file_name=name,
                            mime="image/png" if name.lower().endswith(".png") else "image/jpeg",
                            use_container_width=True,
                        )

                    st.markdown("</div>", unsafe_allow_html=True)


# ============================================================
# FOOTER
# ============================================================
st.markdown("---")
st.markdown(
    """
    <div class="small-muted">
    ✔ Professional UI with high-contrast KPI cards<br>
    ✔ Clickable colorful navigation tiles<br>
    ✔ Interactive error analysis<br>
    ✔ Structured layout for advisor presentation<br><br>
    💡 To enable true What-If real-time predictions,
    save <b>best_model.pkl</b> and <b>model_metadata.json</b>
    from your pipeline.
    </div>
    """,
    unsafe_allow_html=True
)
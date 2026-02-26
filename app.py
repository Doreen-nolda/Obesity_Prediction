# app.py
import os
import glob
import pandas as pd
import numpy as np
import streamlit as st

import plotly.express as px
import plotly.graph_objects as go
import pydeck as pdk

from pipeline_obesity import Config, run_pipeline


# ----------------------------
# Page config + styling
# ----------------------------
st.set_page_config(
    page_title="Census-Tract Obesity Prediction Dashboard",
    page_icon="📍",
    layout="wide",
)

CUSTOM_CSS = """
<style>
/* Make it look more "product-like" */
.block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
h1, h2, h3 { letter-spacing: -0.02em; }
[data-testid="stSidebar"] { padding-top: 1rem; }
.kpi-card {
  border: 1px solid rgba(49, 51, 63, 0.15);
  border-radius: 14px;
  padding: 14px 14px 10px 14px;
  background: white;
}
.small-muted { color: rgba(49, 51, 63, 0.7); font-size: 0.9rem; }
hr { margin: 1rem 0; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ----------------------------
# Helpers
# ----------------------------
@st.cache_data(show_spinner=False)
def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

def safe_read(path: str) -> pd.DataFrame | None:
    try:
        if os.path.exists(path):
            return load_csv(path)
    except Exception:
        return None
    return None

def list_pngs(fig_dir: str) -> list[str]:
    if not fig_dir or not os.path.isdir(fig_dir):
        return []
    files = sorted(glob.glob(os.path.join(fig_dir, "*.png")))
    return files

def kpi(label: str, value: str, note: str = ""):
    st.markdown(
        f"""
        <div class="kpi-card">
          <div class="small-muted">{label}</div>
          <div style="font-size: 1.6rem; font-weight: 700; margin-top: 4px;">{value}</div>
          <div class="small-muted" style="margin-top: 6px;">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

def find_first_existing(paths: list[str]) -> str:
    for p in paths:
        if p and os.path.exists(p):
            return p
    return ""

def load_predictions(out_dir: str) -> pd.DataFrame | None:
    # load all fold predictions (sklearn + torch) if present
    parts = []

    sk_dir = os.path.join(out_dir, "fold_predictions")
    if os.path.isdir(sk_dir):
        for f in glob.glob(os.path.join(sk_dir, "*.csv")):
            d = safe_read(f)
            if d is not None and {"y_true", "y_pred"}.issubset(d.columns):
                if "model" not in d.columns:
                    d["model"] = os.path.basename(f).split("_fold")[0]
                parts.append(d)

    torch_dir = os.path.join(out_dir, "torch_models_light", "fold_predictions")
    if os.path.isdir(torch_dir):
        for f in glob.glob(os.path.join(torch_dir, "*.csv")):
            d = safe_read(f)
            if d is not None and {"y_true", "y_pred"}.issubset(d.columns):
                if "model" not in d.columns:
                    d["model"] = os.path.basename(f).split("_fold")[0]
                parts.append(d)

    if not parts:
        return None

    pred = pd.concat(parts, ignore_index=True)
    # clean
    pred["model"] = pred["model"].astype(str).str.strip()
    for c in ["y_true", "y_pred"]:
        pred[c] = pd.to_numeric(pred[c], errors="coerce")
    pred = pred.dropna(subset=["y_true", "y_pred"])
    # optional residuals
    pred["residual"] = pred["y_true"] - pred["y_pred"]
    pred["abs_error"] = np.abs(pred["residual"])
    return pred

def load_summary(out_dir: str) -> pd.DataFrame | None:
    paths = [
        os.path.join(out_dir, "model_summary_ALL.csv"),
        os.path.join(out_dir, "model_summary_sklearn.csv"),
    ]
    for p in paths:
        d = safe_read(p)
        if d is not None and "model" in d.columns:
            d["model"] = d["model"].astype(str).str.strip()
            # ensure numeric cols
            for c in ["RMSE_mean", "MAE_mean", "R2_mean"]:
                if c in d.columns:
                    d[c] = pd.to_numeric(d[c], errors="coerce")
            return d
    return None

def pick_coord_cols(df: pd.DataFrame) -> tuple[str | None, str | None]:
    # prefer UTM if exists
    for x, y in [("X_UTM", "Y_UTM"), ("Lat", "Long"), ("Lat", "Lon"), ("Latitude", "Longitude")]:
        if x in df.columns and y in df.columns:
            return x, y
    return None, None


# ----------------------------
# Sidebar: inputs + navigation
# ----------------------------
st.sidebar.markdown("## 📍 Obesity Prediction")

data_path = st.sidebar.text_input(
    "Data CSV path",
    value="/Users/doreennoldajehu-appiah/Desktop/4TH_PAPER_2026/Data_Study_MetalsDor.csv"
)
out_dir = st.sidebar.text_input(
    "Output folder (pipeline writes here)",
    value="/Users/doreennoldajehu-appiah/Desktop/4TH_PAPER_2026"
)

st.sidebar.markdown("---")
drop_soil_symbol = st.sidebar.checkbox("Drop Soil_Symbol (optional)", value=True)

st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigation",
    options=[
        "Overview",
        "Data & Spatial Blocks",
        "Model Performance",
        "Predictions & Errors",
        "All Saved Figures",
    ],
    index=0
)

st.sidebar.markdown("---")
run_btn = st.sidebar.button("🚀 Run / Re-run pipeline", use_container_width=True)


# ----------------------------
# Run pipeline (button)
# ----------------------------
if run_btn:
    with st.spinner("Running pipeline (spatial blocks → group CV → models → outputs)…"):
        cfg = Config(
            data_path=data_path,
            out_dir=out_dir,
            drop_soil_symbol=drop_soil_symbol,
        )
        outputs = run_pipeline(cfg)

    st.session_state["pipeline_outputs"] = outputs
    st.success("Pipeline finished and outputs were saved.")


# ----------------------------
# Load outputs (if available)
# ----------------------------
outputs = st.session_state.get("pipeline_outputs", None)
summary = load_summary(out_dir)
pred = load_predictions(out_dir)

# Load raw data for mapping (optional)
df_raw = safe_read(data_path)
if df_raw is not None:
    # normalize columns minimally (keep as-is, but enforce numeric coords if present)
    xcol, ycol = pick_coord_cols(df_raw)
    if xcol and ycol:
        df_raw[xcol] = pd.to_numeric(df_raw[xcol], errors="coerce")
        df_raw[ycol] = pd.to_numeric(df_raw[ycol], errors="coerce")


# ============================================================
# Screen 1: Overview
# ============================================================
if page == "Overview":
    st.title("Predicting Census-Tract Obesity Prevalence")
    st.markdown(
        "This dashboard runs your **scale-aware spatial validation pipeline** and shows results with **interactive figures**."
    )

    c1, c2, c3, c4 = st.columns(4)

    # KPIs
    if summary is not None and len(summary) > 0 and "RMSE_mean" in summary.columns:
        best = summary.sort_values("RMSE_mean").iloc[0]
        with c1: kpi("Best model", str(best["model"]), "Lowest RMSE under spatial CV")
        with c2: kpi("Best RMSE", f"{best['RMSE_mean']:.3f}", "Lower is better")
        with c3: kpi("Best MAE", f"{best['MAE_mean']:.3f}" if "MAE_mean" in best else "—", "Lower is better")
        with c4: kpi("Best R²", f"{best['R2_mean']:.3f}" if "R2_mean" in best else "—", "Higher is better")
    else:
        with c1: kpi("Pipeline status", "Not run", "Click “Run / Re-run pipeline”")
        with c2: kpi("Outputs", "—")
        with c3: kpi("Outputs", "—")
        with c4: kpi("Outputs", "—")

    st.markdown("---")

    st.subheader("What you can do here")
    st.markdown(
        "- Run the full pipeline from the sidebar\n"
        "- Inspect spatial blocks and obesity patterns\n"
        "- Compare models under **group (spatial) cross-validation**\n"
        "- Explore prediction errors and model behavior interactively\n"
        "- View every saved figure the pipeline generated\n"
    )

    if outputs:
        st.subheader("Latest pipeline output folders")
        st.code(f"Figures: {outputs.get('fig_dir','')}\nTables: {outputs.get('tab_dir','')}\nSummary: {outputs.get('summary_all','')}")


# ============================================================
# Screen 2: Data & Spatial Blocks
# ============================================================
elif page == "Data & Spatial Blocks":
    st.title("Data & Spatial Blocks")

    if df_raw is None:
        st.warning("Could not load your data CSV. Check the path in the sidebar.")
        st.stop()

    xcol, ycol = pick_coord_cols(df_raw)
    if not xcol or not ycol:
        st.warning("No coordinate columns found (expected X_UTM/Y_UTM or Lat/Long).")
        st.stop()

    # If pipeline created spatial_block, show it; otherwise show raw points
    if "spatial_block" in df_raw.columns:
        st.caption("Showing points colored by spatial block.")
        color_col = "spatial_block"
    else:
        st.caption("No spatial_block column in the raw CSV. After running the pipeline, blocks are created inside the pipeline dataset.")
        color_col = None

    # Interactive map with pydeck (works best with Lat/Long)
    # If UTM exists, we still plot as scatter in x/y (not a basemap), but pydeck requires lat/lon for basemap.
    is_latlon = (xcol.lower().startswith("lat") and ycol.lower().startswith("long")) or (xcol == "Lat" and ycol in ["Long", "Lon"])

    left, right = st.columns([1.1, 0.9], gap="large")

    with left:
        st.subheader("Interactive scatter")
        if is_latlon:
            plot_df = df_raw[[xcol, ycol]].copy()
            plot_df = plot_df.dropna()
            plot_df.rename(columns={xcol: "lat", ycol: "lon"}, inplace=True)
            if color_col:
                plot_df[color_col] = df_raw.loc[plot_df.index, color_col].astype(str)

            layer = pdk.Layer(
                "ScatterplotLayer",
                data=plot_df,
                get_position='[lon, lat]',
                get_radius=35,
                pickable=True,
                auto_highlight=True,
                get_fill_color=[200, 30, 30, 120] if not color_col else None,
            )
            view_state = pdk.ViewState(latitude=float(plot_df["lat"].mean()), longitude=float(plot_df["lon"].mean()), zoom=10)
            st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view_state, tooltip={"text": "{lat}, {lon}"}))
        else:
            # UTM: use Plotly scatter (interactive zoom/pan)
            d = df_raw[[xcol, ycol]].copy()
            d = d.dropna()
            if color_col:
                d[color_col] = df_raw.loc[d.index, color_col].astype(str)
                fig = px.scatter(d, x=xcol, y=ycol, color=color_col, opacity=0.6, title="UTM scatter (colored by block)")
            else:
                fig = px.scatter(d, x=xcol, y=ycol, opacity=0.6, title="UTM scatter")
            fig.update_layout(height=520, legend_title_text="Block" if color_col else None)
            st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Quick data checks")
        st.write(f"Rows: **{len(df_raw):,}**")
        st.write(f"Coordinate columns: **{xcol}**, **{ycol}**")

        target = "OBESITY_CrudePrev"
        if target in df_raw.columns:
            tmp = pd.to_numeric(df_raw[target], errors="coerce").dropna()
            if len(tmp) > 0:
                fig = px.histogram(tmp, nbins=30, title="Obesity prevalence distribution")
                fig.update_layout(height=260)
                st.plotly_chart(fig, use_container_width=True)

        # Show sample
        st.markdown("**Preview (top 30 rows):**")
        st.dataframe(df_raw.head(30), use_container_width=True)


# ============================================================
# Screen 3: Model Performance
# ============================================================
elif page == "Model Performance":
    st.title("Model Performance (Spatial Cross-Validation)")

    if summary is None or len(summary) == 0:
        st.warning("No model summary found yet. Run the pipeline from the sidebar.")
        st.stop()

    summary = summary.dropna(subset=["RMSE_mean"]).sort_values("RMSE_mean")
    best_model = summary.iloc[0]["model"]

    st.markdown(f"**Best model:** `{best_model}` (lowest RMSE)")

    c1, c2 = st.columns([1.1, 0.9], gap="large")

    with c1:
        fig = px.bar(
            summary,
            x="model",
            y="RMSE_mean",
            title="RMSE ranking (lower is better)",
            hover_data=["MAE_mean", "R2_mean"] if "MAE_mean" in summary.columns and "R2_mean" in summary.columns else None,
        )
        fig.update_layout(height=520, xaxis_tickangle=-35)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        # MAE vs RMSE bubble + R² color
        if "MAE_mean" in summary.columns and "R2_mean" in summary.columns:
            fig2 = px.scatter(
                summary,
                x="RMSE_mean",
                y="MAE_mean",
                color="R2_mean",
                size=np.clip(summary["R2_mean"].fillna(0.0), 0.01, None),
                hover_name="model",
                title="Trade-off: MAE vs RMSE (color = R²)",
            )
            fig2.update_layout(height=520)
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("MAE_mean / R2_mean not found in the summary file.")

    st.markdown("### Summary table")
    st.dataframe(summary, use_container_width=True)


# ============================================================
# Screen 4: Predictions & Errors
# ============================================================
elif page == "Predictions & Errors":
    st.title("Predictions & Errors (Out-of-Fold)")

    if pred is None or len(pred) == 0:
        st.warning("No fold prediction files found. Ensure save_fold_predictions=True and re-run the pipeline.")
        st.stop()

    model_list = sorted(pred["model"].unique().tolist())
    colA, colB = st.columns([0.55, 0.45])
    with colA:
        model_sel = st.selectbox("Choose model", model_list, index=0)
    with colB:
        show_points = st.slider("Max points to plot", 1000, 50000, 8000, step=1000)

    d = pred[pred["model"] == model_sel].copy()
    if len(d) > show_points:
        d = d.sample(show_points, random_state=42)

    c1, c2 = st.columns(2, gap="large")

    with c1:
        fig = px.scatter(
            d,
            x="y_true",
            y="y_pred",
            title=f"Predicted vs Observed — {model_sel}",
            opacity=0.5,
        )
        # 45-degree line
        mn = float(min(d["y_true"].min(), d["y_pred"].min()))
        mx = float(max(d["y_true"].max(), d["y_pred"].max()))
        fig.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx], mode="lines", name="Perfect prediction"))
        fig.update_layout(height=520)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig2 = px.histogram(
            d,
            x="residual",
            nbins=40,
            title="Residual distribution (y_true − y_pred)",
        )
        fig2.update_layout(height=520)
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("### Error by fold (if fold column exists)")
    if "fold" in pred.columns:
        fold_df = pred[pred["model"] == model_sel].copy()
        fold_df["fold"] = pd.to_numeric(fold_df["fold"], errors="coerce")
        fold_df = fold_df.dropna(subset=["fold"])
        fold_stats = fold_df.groupby("fold").agg(
            RMSE=("residual", lambda r: float(np.sqrt(np.mean(np.square(r))))),
            MAE=("abs_error", "mean"),
            N=("abs_error", "size"),
        ).reset_index()

        fig3 = px.line(fold_stats, x="fold", y="RMSE", markers=True, title="RMSE by fold")
        fig3.update_layout(height=380)
        st.plotly_chart(fig3, use_container_width=True)

        st.dataframe(fold_stats, use_container_width=True)
    else:
        st.info("No fold column found in prediction files.")


# ============================================================
# Screen 5: All Saved Figures
# ============================================================
elif page == "All Saved Figures":
    st.title("All Saved Figures (from pipeline)")

    fig_dir = os.path.join(out_dir, "figures")
    pngs = list_pngs(fig_dir)

    if not pngs:
        st.warning("No .png figures found yet. Run the pipeline first.")
        st.stop()

    st.caption(f"Found **{len(pngs)}** figure files in: {fig_dir}")

    # Display in a responsive grid
    cols = st.columns(2, gap="large")
    for i, f in enumerate(pngs):
        with cols[i % 2]:
            st.image(f, caption=os.path.basename(f), use_container_width=True)
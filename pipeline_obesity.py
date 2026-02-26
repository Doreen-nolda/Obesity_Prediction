# pipeline_obesity.py
# ============================================================
# Pipeline module: household obesity prediction + spatial block CV
# Saves:
#   - model_summary_sklearn.csv
#   - torch_models_light/torch_model_summary.csv (if torch)
#   - model_summary_ALL.csv
#   - fold_predictions/*.csv (+ torch fold preds if torch)
#   - figures/*.png
#   - tables/*.csv
# ============================================================

import os
import re
import gc
import glob
import warnings
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupKFold
from sklearn.cluster import KMeans

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, SplineTransformer
from sklearn.impute import SimpleImputer

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from sklearn.linear_model import ElasticNet, Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import StackingRegressor
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")


# -----------------------
# Config
# -----------------------
@dataclass
class Config:
    data_path: str
    out_dir: str

    target: str = "OBESITY_CrudePrev"

    zillow_col: str = "Home_Value_on_Zillow__"
    taxable_col: str = "Taxable_Home_value"
    home_value_used: str = "HomeValue_Used"

    x_utm_col: str = "X_UTM"
    y_utm_col: str = "Y_UTM"
    lat_col: str = "Lat"
    lon_col: str = "Long"

    n_splits: int = 5
    n_spatial_blocks: Optional[int] = None
    random_state: int = 42

    save_fold_predictions: bool = True

    torch_epochs: int = 25
    torch_epochs_heavy: int = 15
    torch_batch: int = 128
    torch_lr: float = 1e-3

    # UI option (optional)
    drop_soil_symbol: bool = False


# -----------------------
# Utilities
# -----------------------
def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)

def normalize_colname(s: str) -> str:
    s = str(s).strip()
    s = re.sub(r"\s+", " ", s)
    return s

def normalize_all_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [normalize_colname(c) for c in df.columns]
    return df

def resolve_col(df: pd.DataFrame, desired_name: str) -> Optional[str]:
    want = normalize_colname(desired_name)
    for c in df.columns:
        if normalize_colname(c) == want:
            return c
    return None

def keep_existing(df: pd.DataFrame, desired_cols: List[str]) -> List[str]:
    out = []
    for name in desired_cols:
        c = resolve_col(df, name)
        if c and c not in out:
            out.append(c)
    return out

def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

def metrics(y_true, y_pred) -> Dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": rmse(y_true, y_pred),
        "R2": float(r2_score(y_true, y_pred)),
    }

def safe_onehot():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)

def build_preprocessor(numeric_cols: List[str], categorical_cols: List[str]) -> ColumnTransformer:
    num_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", safe_onehot()),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, numeric_cols),
            ("cat", cat_pipe, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False
    )

def build_gam_like_preprocessor(numeric_cols: List[str], categorical_cols: List[str]) -> ColumnTransformer:
    num_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("splines", SplineTransformer(n_knots=5, degree=3, include_bias=False)),
        ("scaler2", StandardScaler(with_mean=False)),
    ])
    cat_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", safe_onehot()),
    ])
    return ColumnTransformer(
        transformers=[
            ("num_spline", num_pipe, numeric_cols),
            ("cat", cat_pipe, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False
    )

def pick_coord_columns(df: pd.DataFrame, cfg: Config) -> Tuple[str, str]:
    x = resolve_col(df, cfg.x_utm_col)
    y = resolve_col(df, cfg.y_utm_col)
    if x and y:
        return x, y

    lat = resolve_col(df, cfg.lat_col)
    lon = resolve_col(df, cfg.lon_col)
    if lat and lon:
        # note: earlier you used (lat, lon) order sometimes; for consistency return (lon,lat) or (lat,lon)
        return lat, lon

    raise ValueError("No coordinates found. Need (X_UTM,Y_UTM) or (Lat,Long).")

def make_spatial_blocks_kmeans(df: pd.DataFrame, xcol: str, ycol: str, n_blocks: int, rs: int) -> pd.Series:
    coords = df[[xcol, ycol]].copy()
    coords[xcol] = pd.to_numeric(coords[xcol], errors="coerce")
    coords[ycol] = pd.to_numeric(coords[ycol], errors="coerce")

    ok = coords.notna().all(axis=1)
    df2 = df.loc[ok].copy()
    coords2 = coords.loc[ok].astype(float)

    if len(df2) < 10:
        raise ValueError("Too few valid-coordinate rows to create spatial blocks.")

    n_blocks = int(max(2, n_blocks))
    n_blocks = min(n_blocks, len(df2))

    Xc = coords2.values
    Xc = (Xc - Xc.mean(axis=0)) / (Xc.std(axis=0) + 1e-12)

    km = KMeans(n_clusters=n_blocks, random_state=rs, n_init=20)
    labels = km.fit_predict(Xc)

    return pd.Series(labels, index=df2.index, name="spatial_block")


# -----------------------
# Torch optional
# -----------------------
def has_torch() -> bool:
    try:
        import torch  # noqa
        return True
    except Exception:
        return False


class TorchTabularRegressor:
    def __init__(self, model_type: str, epochs: int, lr: float, batch_size: int, seed: int = 42):
        self.model_type = model_type
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.model_ = None
        self.device_ = "cpu"

    def _set_seed(self):
        import torch
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

    def _build(self, input_dim: int):
        import torch.nn as nn

        if self.model_type == "cnn1d":
            return nn.Sequential(
                nn.Unflatten(1, (1, input_dim)),
                nn.Conv1d(1, 8, kernel_size=5, padding=2),
                nn.ReLU(),
                nn.Conv1d(8, 16, kernel_size=5, padding=2),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
                nn.Linear(16, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
            )

        if self.model_type == "transformer":
            d_model = 32
            nhead = 4
            num_layers = 1

            class FeatureTransformer(nn.Module):
                def __init__(self, n_features: int):
                    super().__init__()
                    self.token_embed = nn.Linear(1, d_model)
                    enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
                    self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
                    self.head = nn.Sequential(
                        nn.LayerNorm(d_model),
                        nn.Linear(d_model, 32),
                        nn.ReLU(),
                        nn.Linear(32, 1),
                    )

                def forward(self, x):
                    x = x.unsqueeze(-1)       # (B, F, 1)
                    z = self.token_embed(x)   # (B, F, d_model)
                    z = self.encoder(z)       # (B, F, d_model)
                    z = z.mean(dim=1)         # pool
                    return self.head(z)

            return FeatureTransformer(input_dim)

        if self.model_type == "autoencoder":
            latent = 16

            class AEReg(nn.Module):
                def __init__(self, n_features: int):
                    super().__init__()
                    self.enc = nn.Sequential(
                        nn.Linear(n_features, 64),
                        nn.ReLU(),
                        nn.Linear(64, latent),
                    )
                    self.dec = nn.Sequential(
                        nn.Linear(latent, 64),
                        nn.ReLU(),
                        nn.Linear(64, n_features),
                    )
                    self.reg = nn.Sequential(
                        nn.Linear(latent, 32),
                        nn.ReLU(),
                        nn.Linear(32, 1),
                    )

                def forward(self, x):
                    z = self.enc(x)
                    xhat = self.dec(z)
                    yhat = self.reg(z)
                    return yhat, xhat

            return AEReg(input_dim)

        raise ValueError(f"Unknown torch model_type: {self.model_type}")

    def fit(self, X: np.ndarray, y: np.ndarray):
        import torch
        import torch.nn as nn
        from torch.utils.data import TensorDataset, DataLoader

        self._set_seed()
        input_dim = X.shape[1]
        self.model_ = self._build(input_dim).to(self.device_)

        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y.reshape(-1, 1), dtype=torch.float32)
        dl = DataLoader(TensorDataset(X_t, y_t), batch_size=self.batch_size, shuffle=True)

        opt = torch.optim.Adam(self.model_.parameters(), lr=self.lr)
        mse = nn.MSELoss()

        for _ in range(self.epochs):
            self.model_.train()
            for xb, yb in dl:
                xb = xb.to(self.device_)
                yb = yb.to(self.device_)
                opt.zero_grad()

                if self.model_type == "autoencoder":
                    yhat, xhat = self.model_(xb)
                    loss = mse(yhat, yb) + 0.2 * mse(xhat, xb)
                else:
                    yhat = self.model_(xb)
                    loss = mse(yhat, yb)

                loss.backward()
                opt.step()

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        import torch
        X_t = torch.tensor(X, dtype=torch.float32).to(self.device_)
        self.model_.eval()
        with torch.no_grad():
            if self.model_type == "autoencoder":
                yhat, _ = self.model_(X_t)
            else:
                yhat = self.model_(X_t)
        return yhat.detach().cpu().numpy().reshape(-1)


# -----------------------
# CV runner (sklearn)
# -----------------------
def run_group_cv_sklearn(
    df: pd.DataFrame,
    X_df: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    xcol: str,
    ycol: str,
    models: Dict[str, Any],
    out_dir: str,
    n_splits: int,
    save_fold_preds: bool = True
) -> pd.DataFrame:
    ensure_dir(out_dir)
    fold_dir = os.path.join(out_dir, "fold_predictions")
    ensure_dir(fold_dir)

    gkf = GroupKFold(n_splits=n_splits)

    summary_rows = []
    all_preds = []

    for name, model in models.items():
        fold_rows = []
        for fold, (tr_idx, te_idx) in enumerate(gkf.split(X_df, y, groups=groups), start=1):
            X_tr, X_te = X_df.iloc[tr_idx], X_df.iloc[te_idx]
            y_tr, y_te = y[tr_idx], y[te_idx]

            model.fit(X_tr, y_tr)
            y_hat = model.predict(X_te)

            m = metrics(y_te, y_hat)
            m.update({
                "model": name,
                "fold": fold,
                "n_test": int(len(te_idx)),
                "n_test_blocks": int(pd.Series(groups[te_idx]).nunique()),
            })
            fold_rows.append(m)

            if save_fold_preds:
                pred = pd.DataFrame({
                    "model": name,
                    "fold": fold,
                    "spatial_block": groups[te_idx],
                    xcol: df.iloc[te_idx][xcol].values,
                    ycol: df.iloc[te_idx][ycol].values,
                    "y_true": y_te,
                    "y_pred": y_hat,
                })
                idcol = resolve_col(df, "DrEOG_ID")
                if idcol:
                    pred.insert(0, "DrEOG_ID", df.iloc[te_idx][idcol].values)
                pred.to_csv(os.path.join(fold_dir, f"{name}_fold{fold}_preds.csv"), index=False)
                all_preds.append(pred)

        fold_df = pd.DataFrame(fold_rows)
        fold_df.to_csv(os.path.join(out_dir, f"{name}_fold_metrics.csv"), index=False)

        summary_rows.append({
            "model": name,
            "MAE_mean": float(fold_df["MAE"].mean()),
            "RMSE_mean": float(fold_df["RMSE"].mean()),
            "R2_mean": float(fold_df["R2"].mean()),
            "MAE_std": float(fold_df["MAE"].std(ddof=1)),
            "RMSE_std": float(fold_df["RMSE"].std(ddof=1)),
            "R2_std": float(fold_df["R2"].std(ddof=1)),
        })

    summary = pd.DataFrame(summary_rows).sort_values("RMSE_mean", ascending=True)
    summary.to_csv(os.path.join(out_dir, "model_summary_sklearn.csv"), index=False)

    if all_preds:
        pd.concat(all_preds, ignore_index=True).to_csv(os.path.join(out_dir, "cv_predictions_sklearn.csv"), index=False)

    return summary


# -----------------------
# Main entry used by Streamlit
# -----------------------
def run_pipeline(cfg: Config) -> Dict[str, str]:
    """
    Runs the pipeline and returns key output paths for Streamlit to load.
    """

    ensure_dir(cfg.out_dir)
    fig_dir = os.path.join(cfg.out_dir, "figures")
    tab_dir = os.path.join(cfg.out_dir, "tables")
    ensure_dir(fig_dir)
    ensure_dir(tab_dir)

    # -----------------------
    # Load + cleaning
    # -----------------------
    df = pd.read_csv(cfg.data_path)
    df = normalize_all_columns(df)

    geom = resolve_col(df, "geometry")
    if geom:
        df = df.drop(columns=[geom])

    if cfg.drop_soil_symbol:
        ss = resolve_col(df, "Soil_Symbol")
        if ss and ss in df.columns:
            df = df.drop(columns=[ss])

    target_col = resolve_col(df, cfg.target)
    if not target_col:
        raise ValueError(f"Target column '{cfg.target}' not found.")

    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df = df.dropna(subset=[target_col]).reset_index(drop=True)

    # Home value used
    zcol = resolve_col(df, cfg.zillow_col)
    tcol = resolve_col(df, cfg.taxable_col)
    if not zcol or not tcol:
        raise ValueError("Missing Zillow and/or Taxable home value columns.")

    df[cfg.home_value_used] = pd.to_numeric(df[zcol], errors="coerce").fillna(
        pd.to_numeric(df[tcol], errors="coerce")
    )

    # -----------------------
    # Feature selection
    # -----------------------
    desired_features = [
        cfg.home_value_used,
        "Year_House_built",
        "Pb", "Cd", "Zn", "Se", "Cu",
        "Percent_Soil_Clay",
        "Percent_Soil_ Silt",
        "Percent_Soil_Silt",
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
    ]
    # only include Soil_Symbol if not dropped
    if not cfg.drop_soil_symbol:
        desired_features.append("Soil_Symbol")

    feature_cols = keep_existing(df, desired_features)
    if not feature_cols:
        raise ValueError("No feature columns resolved. Check your dataset columns.")

    # -----------------------
    # Spatial blocks
    # -----------------------
    xcol, ycol = pick_coord_columns(df, cfg)
    n_blocks = int(cfg.n_spatial_blocks) if cfg.n_spatial_blocks is not None else max(cfg.n_splits * 3, cfg.n_splits)

    blocks = make_spatial_blocks_kmeans(df, xcol, ycol, n_blocks=n_blocks, rs=cfg.random_state)
    df = df.loc[blocks.index].copy().reset_index(drop=True)
    df["spatial_block"] = blocks.values.astype(int)

    if df["spatial_block"].nunique() < cfg.n_splits:
        raise ValueError("Not enough spatial blocks for the requested folds.")

    # -----------------------
    # Prepare X/y/groups
    # -----------------------
    X_df = df[feature_cols].copy()
    y = df[target_col].astype(float).values
    groups = df["spatial_block"].values.astype(int)

    for cname in ["Existing_Vegetation_Type_2010", "Soil_Symbol"]:
        cc = resolve_col(df, cname)
        if cc and cc in X_df.columns:
            X_df[cc] = X_df[cc].astype("object")

    categorical_cols = [c for c in X_df.columns if X_df[c].dtype == "object"]
    numeric_cols = [c for c in X_df.columns if c not in categorical_cols]
    for c in numeric_cols:
        X_df[c] = pd.to_numeric(X_df[c], errors="coerce")

    pre = build_preprocessor(numeric_cols, categorical_cols)
    pre_gam = build_gam_like_preprocessor(numeric_cols, categorical_cols)

    # -----------------------
    # Correlation heatmap
    # -----------------------
    corr_df = df[[c for c in feature_cols if c in df.columns] + [target_col]].copy()
    for c in corr_df.columns:
        corr_df[c] = pd.to_numeric(corr_df[c], errors="coerce")
    corr = corr_df.corr()

    plt.figure(figsize=(10, 8))
    plt.imshow(corr.values, aspect="auto")
    plt.colorbar()
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
    plt.yticks(range(len(corr.index)), corr.index)
    plt.title("Correlation Heatmap (Numeric Features + Target)")
    plt.tight_layout()
    heat_path = os.path.join(fig_dir, "correlation_heatmap.png")
    plt.savefig(heat_path, dpi=200)
    plt.close()

    # -----------------------
    # Models
    # -----------------------
    sk_models: Dict[str, Any] = {
        "ElasticNet": Pipeline([
            ("preprocess", pre),
            ("model", ElasticNet(alpha=0.05, l1_ratio=0.5, random_state=cfg.random_state, max_iter=50_000))
        ]),
        "GAM_like_Splines+Ridge": Pipeline([
            ("preprocess", pre_gam),
            ("model", Ridge(alpha=20.0))
        ]),
        "GradientBoosting": Pipeline([
            ("preprocess", pre),
            ("model", HistGradientBoostingRegressor(
                random_state=cfg.random_state, max_depth=6, learning_rate=0.05, max_iter=800
            ))
        ]),
        "RandomForest": Pipeline([
            ("preprocess", pre),
            ("model", RandomForestRegressor(
                random_state=cfg.random_state, n_estimators=700, n_jobs=-1, min_samples_leaf=2
            ))
        ]),
        "MLP_sklearn": Pipeline([
            ("preprocess", pre),
            ("model", MLPRegressor(
                hidden_layer_sizes=(128, 64), max_iter=3000, random_state=cfg.random_state
            ))
        ]),
    }

    stack_base = [
        ("enet", sk_models["ElasticNet"]),
        ("gb", sk_models["GradientBoosting"]),
        ("rf", sk_models["RandomForest"]),
    ]
    sk_models["StackedEnsemble"] = StackingRegressor(
        estimators=stack_base,
        final_estimator=Ridge(alpha=1.0),
        passthrough=False
    )

    sk_summary = run_group_cv_sklearn(
        df=df, X_df=X_df, y=y, groups=groups,
        xcol=xcol, ycol=ycol,
        models=sk_models,
        out_dir=cfg.out_dir,
        n_splits=cfg.n_splits,
        save_fold_preds=cfg.save_fold_predictions
    )

    # -----------------------
    # Torch (optional)
    # -----------------------
    torch_summary_path = os.path.join(cfg.out_dir, "torch_models_light", "torch_model_summary.csv")
    if has_torch():
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

        torch_out_dir = os.path.join(cfg.out_dir, "torch_models_light")
        ensure_dir(torch_out_dir)
        torch_fold_dir = os.path.join(torch_out_dir, "fold_predictions")
        ensure_dir(torch_fold_dir)

        TORCH_MODELS_TO_RUN = ["cnn1d", "transformer", "autoencoder"]
        gkf = GroupKFold(n_splits=cfg.n_splits)

        torch_rows = []
        torch_preds = []

        for model_type in TORCH_MODELS_TO_RUN:
            model_name = {
                "cnn1d": "CNN1D_torch_light",
                "transformer": "Transformer_torch_light",
                "autoencoder": "AutoencoderReg_torch_light",
            }[model_type]

            epochs = cfg.torch_epochs if model_type == "cnn1d" else cfg.torch_epochs_heavy

            fold_metrics_list = []
            for fold, (tr_idx, te_idx) in enumerate(gkf.split(X_df, y, groups=groups), start=1):
                gc.collect()

                X_tr_df, X_te_df = X_df.iloc[tr_idx], X_df.iloc[te_idx]
                y_tr, y_te = y[tr_idx], y[te_idx]

                pre_fit = pre.fit(X_tr_df)  # NO leakage
                X_tr = np.asarray(pre_fit.transform(X_tr_df), dtype=np.float32)
                X_te = np.asarray(pre_fit.transform(X_te_df), dtype=np.float32)

                reg = TorchTabularRegressor(
                    model_type=model_type,
                    epochs=epochs,
                    lr=cfg.torch_lr,
                    batch_size=cfg.torch_batch,
                    seed=cfg.random_state
                )
                reg.fit(X_tr, y_tr)
                y_hat = reg.predict(X_te)

                m = metrics(y_te, y_hat)
                m.update({"model": model_name, "fold": fold, "n_test": int(len(te_idx))})
                fold_metrics_list.append(m)

                if cfg.save_fold_predictions:
                    pred = pd.DataFrame({
                        "model": model_name,
                        "fold": fold,
                        "spatial_block": groups[te_idx],
                        xcol: df.iloc[te_idx][xcol].values,
                        ycol: df.iloc[te_idx][ycol].values,
                        "y_true": y_te,
                        "y_pred": y_hat,
                    })
                    idcol = resolve_col(df, "DrEOG_ID")
                    if idcol:
                        pred.insert(0, "DrEOG_ID", df.iloc[te_idx][idcol].values)
                    pred.to_csv(os.path.join(torch_fold_dir, f"{model_name}_fold{fold}_preds.csv"), index=False)
                    torch_preds.append(pred)

            fold_df = pd.DataFrame(fold_metrics_list)
            fold_df.to_csv(os.path.join(torch_out_dir, f"{model_name}_fold_metrics.csv"), index=False)

            torch_rows.append({
                "model": model_name,
                "MAE_mean": float(fold_df["MAE"].mean()),
                "RMSE_mean": float(fold_df["RMSE"].mean()),
                "R2_mean": float(fold_df["R2"].mean()),
            })

            pd.DataFrame(torch_rows).sort_values("RMSE_mean").to_csv(torch_summary_path, index=False)

        if torch_preds:
            pd.concat(torch_preds, ignore_index=True).to_csv(
                os.path.join(torch_out_dir, "cv_predictions_torch_light.csv"),
                index=False
            )
    # else: torch not installed, silently skip

    # -----------------------
    # Combine summaries
    # -----------------------
    dfs = [pd.read_csv(os.path.join(cfg.out_dir, "model_summary_sklearn.csv"))]
    if os.path.exists(torch_summary_path):
        dfs.append(pd.read_csv(torch_summary_path))

    all_summary = pd.concat(dfs, ignore_index=True).sort_values("RMSE_mean", ascending=True)
    all_summary_path = os.path.join(cfg.out_dir, "model_summary_ALL.csv")
    all_summary.to_csv(all_summary_path, index=False)

    # -----------------------
    # Quick figures
    # -----------------------
    # RMSE ranking
    plt.figure(figsize=(10, 4))
    plt.bar(all_summary["model"], all_summary["RMSE_mean"])
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("RMSE_mean")
    plt.title("Model Comparison (Spatial CV) — RMSE Ranking")
    plt.tight_layout()
    rmse_rank_path = os.path.join(fig_dir, "rmse_ranking.png")
    plt.savefig(rmse_rank_path, dpi=200)
    plt.close()

    # Best model pred vs obs
    best_model = all_summary.iloc[0]["model"]
    pred_files = []
    sk_pred_dir = os.path.join(cfg.out_dir, "fold_predictions")
    if os.path.isdir(sk_pred_dir):
        pred_files += [os.path.join(sk_pred_dir, f) for f in os.listdir(sk_pred_dir) if f.endswith(".csv")]
    torch_pred_dir = os.path.join(cfg.out_dir, "torch_models_light", "fold_predictions")
    if os.path.isdir(torch_pred_dir):
        pred_files += [os.path.join(torch_pred_dir, f) for f in os.listdir(torch_pred_dir) if f.endswith(".csv")]

    preds = []
    for p in pred_files:
        try:
            tmp = pd.read_csv(p)
            if "model" in tmp.columns and str(tmp["model"].iloc[0]).strip() == str(best_model).strip():
                if {"y_true", "y_pred"}.issubset(tmp.columns):
                    preds.append(tmp[["y_true", "y_pred"]])
        except Exception:
            pass

    pred_vs_obs_path = ""
    if preds:
        best_preds = pd.concat(preds, ignore_index=True)
        plt.figure(figsize=(5, 5))
        plt.scatter(best_preds["y_true"], best_preds["y_pred"], s=10)
        mn = float(min(best_preds["y_true"].min(), best_preds["y_pred"].min()))
        mx = float(max(best_preds["y_true"].max(), best_preds["y_pred"].max()))
        plt.plot([mn, mx], [mn, mx])
        plt.xlabel("Observed")
        plt.ylabel("Predicted")
        plt.title(f"Predicted vs Observed — {best_model}")
        plt.tight_layout()
        pred_vs_obs_path = os.path.join(fig_dir, f"pred_vs_obs_{str(best_model)}.png".replace("/", "_"))
        plt.savefig(pred_vs_obs_path, dpi=200)
        plt.close()

    return {
        "out_dir": cfg.out_dir,
        "fig_dir": fig_dir,
        "tab_dir": tab_dir,
        "summary_all": all_summary_path,
        "heatmap": heat_path,
        "rmse_rank": rmse_rank_path,
        "pred_vs_obs": pred_vs_obs_path,
    }
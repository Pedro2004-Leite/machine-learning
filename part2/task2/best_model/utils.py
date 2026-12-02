"""Feature construction and multiclass models for Task 2 (Pseudo-nitzschia {0, 1, 2, 3}).

Shared by training_code/train.py and best_model/my_model.py.
Uses explicit NumPy/Pandas transformations only (no sklearn Pipelines or Transformers).
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

DAYS = 365

# Skewed biomass/uncertainty families benefit from log1p compression
LOG_FAMILIES = [
    "CHL", "CHL_uncertainty",
    "DIATO", "DIATO_uncertainty",
    "DINO", "DINO_uncertainty",
    "GREEN", "GREEN_uncertainty",
    "HAPTO", "HAPTO_uncertainty",
    "MICRO", "MICRO_uncertainty",
    "NANO", "NANO_uncertainty",
    "PICO", "PICO_uncertainty",
    "PROCHLO", "PROCHLO_uncertainty",
    "PROKAR", "PROKAR_uncertainty",
]
RAW_FAMILIES = ["SST", "UI"]
ALL_FAMILIES = RAW_FAMILIES + LOG_FAMILIES

# Temporal windows over the 0..45 day lags
LAG_WINDOWS = {
    "w1_7": list(range(1, 8)),
    "w8_21": list(range(8, 22)),
    "w22_45": list(range(22, 46)),
}

DEFAULT_SPEC = {
    "season": ["cos1", "sin1", "cos2", "sin2"],
    "cluster": "onehot",
    "zscore": True,
}


def seasonal_terms(dates: pd.Series, terms: list[str]) -> list[np.ndarray]:
    """Harmonic cos/sin terms of the day of year."""
    day = pd.to_datetime(dates).dt.dayofyear.to_numpy()
    angle = 2.0 * np.pi * day / DAYS
    out = []
    for term in terms:
        h = int(term[3:])
        out.append(np.cos(h * angle) if term[:3] == "cos" else np.sin(h * angle))
    return out


def extract_raw_feature_table(df: pd.DataFrame, spec: dict = DEFAULT_SPEC) -> pd.DataFrame:
    """Collapse 1012 raw lag columns into dense, domain-aligned temporal window features."""
    n = len(df)
    cols_dict: dict[str, np.ndarray] = {}

    # 1. Harmonic seasonal features
    if spec.get("season"):
        s_terms = seasonal_terms(df["Date"], spec["season"])
        for name, arr in zip(spec["season"], s_terms):
            cols_dict[name] = arr.astype(np.float64)

    # 2. Temporal window aggregations for each environmental & phytoplankton family
    for fam in ALL_FAMILIES:
        use_log = fam in LOG_FAMILIES

        # Current day (lag0)
        lag0_col = f"{fam}_lag0"
        if lag0_col in df.columns:
            v0 = pd.to_numeric(df[lag0_col], errors="coerce").to_numpy(dtype=np.float64)
            if use_log:
                v0 = np.where(np.isnan(v0), np.nan, np.log1p(np.maximum(0.0, v0)))
        else:
            v0 = np.full(n, np.nan, dtype=np.float64)

        cols_dict[f"{fam}_lag0"] = v0
        cols_dict[f"{fam}_lag0_isna"] = np.isnan(v0).astype(np.float64)

        # Rolling historical windows (w1_7, w8_21, w22_45)
        for win_name, lag_list in LAG_WINDOWS.items():
            win_cols = [f"{fam}_lag{k}" for k in lag_list if f"{fam}_lag{k}" in df.columns]
            if not win_cols:
                cols_dict[f"{fam}_{win_name}_mean"] = np.full(n, np.nan, dtype=np.float64)
                cols_dict[f"{fam}_{win_name}_std"] = np.full(n, np.nan, dtype=np.float64)
                cols_dict[f"{fam}_{win_name}_isna"] = np.ones(n, dtype=np.float64)
                continue

            mat = df[win_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
            if use_log:
                mat = np.where(np.isnan(mat), np.nan, np.log1p(np.maximum(0.0, mat)))

            valid_counts = np.sum(~np.isnan(mat), axis=1)
            all_missing = valid_counts == 0

            # Suppress warnings on all-NaN rows and fill safely
            with np.errstate(invalid="ignore"):
                w_mean = np.nanmean(mat, axis=1)
                w_std = np.nanstd(mat, axis=1)

            w_std = np.where(valid_counts <= 1, 0.0, w_std)
            w_mean[all_missing] = np.nan
            w_std[all_missing] = np.nan

            cols_dict[f"{fam}_{win_name}_mean"] = w_mean
            cols_dict[f"{fam}_{win_name}_std"] = w_std
            cols_dict[f"{fam}_{win_name}_isna"] = all_missing.astype(np.float64)

    return pd.DataFrame(cols_dict, index=df.index)


def fit_state(train: pd.DataFrame, spec: dict = DEFAULT_SPEC) -> dict:
    """Fit training medians and z-score statistics explicitly on training rows."""
    feat_df = extract_raw_feature_table(train, spec)
    feature_cols = list(feat_df.columns)

    medians = {}
    for col in feature_cols:
        med = float(feat_df[col].median())
        medians[col] = 0.0 if np.isnan(med) else med
        feat_df[col] = feat_df[col].fillna(medians[col])

    block = feat_df.to_numpy(dtype=np.float64)
    mean = block.mean(axis=0)
    std = block.std(axis=0)
    std[std == 0.0] = 1.0

    if not spec.get("zscore", True):
        mean = np.zeros(block.shape[1], dtype=np.float64)
        std = np.ones(block.shape[1], dtype=np.float64)

    clusters = sorted(int(c) for c in train["spatial_cluster"].dropna().unique())
    return {
        "spec": spec,
        "feature_cols": feature_cols,
        "clusters": clusters,
        "medians": medians,
        "mean": mean,
        "std": std,
    }


def transform(df: pd.DataFrame, state: dict, apply_zscore: bool = True) -> np.ndarray:
    """Build explicit design matrix X for inference or training."""
    spec = state["spec"]
    feat_df = extract_raw_feature_table(df, spec)

    for col in state["feature_cols"]:
        feat_df[col] = feat_df[col].fillna(state["medians"][col])

    block = feat_df[state["feature_cols"]].to_numpy(dtype=np.float64)
    if apply_zscore:
        block = (block - state["mean"]) / state["std"]

    parts = [block]
    if spec.get("cluster") == "onehot":
        cl_arr = pd.to_numeric(df["spatial_cluster"], errors="coerce").fillna(-1).astype(int).to_numpy()
        one_hot = np.column_stack([(cl_arr == c).astype(np.float64) for c in state["clusters"]])
        parts.append(one_hot)

    return np.hstack(parts)


def fit_logreg_multiclass(
    train: pd.DataFrame,
    spec: dict = DEFAULT_SPEC,
    C: float = 0.1,
    class_weight: str = "balanced",
) -> dict:
    """Multinomial L2 Logistic Regression with balanced class weights for BAcc."""
    state = fit_state(train, spec)
    x_tr = transform(train, state, apply_zscore=True)
    y_tr = train["PN"].to_numpy(dtype=np.int64)

    estimator = LogisticRegression(
        C=C,
        class_weight=class_weight,
        max_iter=1000,
        random_state=42,
    )
    estimator.fit(x_tr, y_tr)
    state["estimator"] = estimator
    state["family"] = "Logistic Regression"
    return state


def fit_extra_trees_multiclass(
    train: pd.DataFrame,
    spec: dict = DEFAULT_SPEC,
    n_estimators: int = 400,
    min_samples_leaf: int = 3,
    max_features: str = "sqrt",
    class_weight: str = "balanced_subsample",
    seed: int = 42,
) -> dict:
    """Extra Trees Classifier on unscaled aggregated features with balanced subsample weights."""
    state = fit_state(train, spec)
    x_tr = transform(train, state, apply_zscore=False)
    y_tr = train["PN"].to_numpy(dtype=np.int64)

    estimator = ExtraTreesClassifier(
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        class_weight=class_weight,
        random_state=seed,
        n_jobs=-1,
    )
    estimator.fit(x_tr, y_tr)
    state["estimator"] = estimator
    state["family"] = "Extra Trees"
    return state


def predict_classes(model: dict, df: pd.DataFrame) -> np.ndarray:
    """Predict discrete PN class labels in {0, 1, 2, 3}."""
    use_z = model["family"] == "Logistic Regression"
    x_mat = transform(df, model, apply_zscore=use_z)
    preds = model["estimator"].predict(x_mat).astype(np.int64)
    return preds.reshape(-1)


def score_bacc(model: dict, df: pd.DataFrame) -> float:
    """Compute Balanced Accuracy (macro-averaged recall across {0, 1, 2, 3})."""
    y_true = df["PN"].to_numpy(dtype=np.int64)
    y_pred = predict_classes(model, df)
    return float(balanced_accuracy_score(y_true, y_pred))
"""Task 2 feature construction, ordinal/multiclass models, and BAcc threshold tuning.

Uses explicit NumPy/Pandas transformations only (compliant with Section 7 rules).
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

DAYS = 365

RAW_FAMILIES = ["SST", "UI"]
LOG_FAMILIES = ["CHL", "DIATO", "MICRO", "DINO", "PICO", "GREEN", "PROKAR"]
ALL_FAMILIES = RAW_FAMILIES + LOG_FAMILIES

LAG_WINDOWS = {
    "w1_7": list(range(1, 8)),
    "w8_21": list(range(8, 22)),
    "w22_45": list(range(22, 46)),
}

DEFAULT_SPEC = {
    "season": ["cos1", "sin1", "cos2", "sin2"],
    "cluster": "onehot",
}


def seasonal_terms(dates: pd.Series, terms: list[str]) -> list[np.ndarray]:
    day = pd.to_datetime(dates).dt.dayofyear.to_numpy()
    angle = 2.0 * np.pi * day / DAYS
    out = []
    for term in terms:
        h = int(term[3:])
        out.append(np.cos(h * angle) if term[:3] == "cos" else np.sin(h * angle))
    return out


def extract_raw_feature_table(df: pd.DataFrame, spec: dict = DEFAULT_SPEC) -> pd.DataFrame:
    """Build compact, high-signal temporal features (~65 columns instead of 158)."""
    n = len(df)
    cols_dict: dict[str, np.ndarray] = {}

    if spec.get("season"):
        for name, arr in zip(spec["season"], seasonal_terms(df["Date"], spec["season"])):
            cols_dict[name] = arr.astype(np.float64)

    for fam in ALL_FAMILIES:
        use_log = fam in LOG_FAMILIES
        lag0_col = f"{fam}_lag0"
        if lag0_col in df.columns:
            v0 = pd.to_numeric(df[lag0_col], errors="coerce").to_numpy(dtype=np.float64)
            if use_log:
                v0 = np.where(np.isnan(v0), np.nan, np.log1p(np.maximum(0.0, v0)))
        else:
            v0 = np.full(n, np.nan, dtype=np.float64)

        cols_dict[f"{fam}_lag0"] = v0

        win_means = {}
        for win_name, lag_list in LAG_WINDOWS.items():
            win_cols = [f"{fam}_lag{k}" for k in lag_list if f"{fam}_lag{k}" in df.columns]
            if not win_cols:
                w_mean = np.full(n, np.nan, dtype=np.float64)
            else:
                mat = df[win_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
                if use_log:
                    mat = np.where(np.isnan(mat), np.nan, np.log1p(np.maximum(0.0, mat)))
                all_missing = np.sum(~np.isnan(mat), axis=1) == 0
                with np.errstate(invalid="ignore"):
                    w_mean = np.nanmean(mat, axis=1)
                w_mean[all_missing] = np.nan

            win_means[win_name] = w_mean
            cols_dict[f"{fam}_{win_name}_mean"] = w_mean

        cols_dict[f"{fam}_trend_7d"] = v0 - win_means["w1_7"]

    if "DIATO_lag0" in cols_dict:
        cols_dict["phyto_lag0_avail"] = (~np.isnan(cols_dict["DIATO_lag0"])).astype(np.float64)
    if "CHL_lag0" in cols_dict:
        cols_dict["chl_lag0_avail"] = (~np.isnan(cols_dict["CHL_lag0"])).astype(np.float64)

    return pd.DataFrame(cols_dict, index=df.index)


def fit_state(train: pd.DataFrame, spec: dict = DEFAULT_SPEC) -> dict:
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

    clusters = sorted(int(c) for c in train["spatial_cluster"].dropna().unique())
    return {
        "spec": spec,
        "feature_cols": feature_cols,
        "clusters": clusters,
        "medians": medians,
        "mean": mean,
        "std": std,
    }


def transform(df: pd.DataFrame, state: dict, impute: bool = True, apply_zscore: bool = True) -> np.ndarray:
    spec = state["spec"]
    feat_df = extract_raw_feature_table(df, spec)

    if impute:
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


def ordinal_proba_from_binary_models(binary_estimators: list, x_mat: np.ndarray) -> np.ndarray:
    """Convert 3 cumulative binary models P(y>=1), P(y>=2), P(y>=3) into 4 class probabilities."""
    p_ge1 = binary_estimators[0].predict_proba(x_mat)[:, 1]
    p_ge2 = binary_estimators[1].predict_proba(x_mat)[:, 1]
    p_ge3 = binary_estimators[2].predict_proba(x_mat)[:, 1]

    p_ge2 = np.minimum(p_ge1, p_ge2)
    p_ge3 = np.minimum(p_ge2, p_ge3)

    p0 = 1.0 - p_ge1
    p1 = p_ge1 - p_ge2
    p2 = p_ge2 - p_ge3
    p3 = p_ge3

    probs = np.column_stack([p0, p1, p2, p3])
    probs = np.clip(probs, 1e-6, 1.0)
    return probs / probs.sum(axis=1, keepdims=True)


def fit_ordinal_logreg(train: pd.DataFrame, spec: dict = DEFAULT_SPEC, C: float = 0.05) -> dict:
    """Ordinal Logistic Regression (3 cumulative binary thresholds)."""
    state = fit_state(train, spec)
    x_tr = transform(train, state, impute=True, apply_zscore=True)
    y_tr = train["PN"].to_numpy(dtype=np.int64)

    estimators = []
    for thresh in (1, 2, 3):
        y_bin = (y_tr >= thresh).astype(np.int64)
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=1000, random_state=42)
        clf.fit(x_tr, y_bin)
        estimators.append(clf)

    state["estimators"] = estimators
    state["family"] = "Ordinal Logistic Regression"
    state["class_multipliers"] = np.ones(4, dtype=np.float64)
    return state


def fit_ordinal_hgb(
    train: pd.DataFrame,
    spec: dict = DEFAULT_SPEC,
    max_leaf_nodes: int = 15,
    learning_rate: float = 0.03,
    min_samples_leaf: int = 15,
) -> dict:
    """Ordinal HistGradientBoosting with native NaN support."""
    state = fit_state(train, spec)
    x_tr = transform(train, state, impute=False, apply_zscore=False)
    y_tr = train["PN"].to_numpy(dtype=np.int64)

    estimators = []
    for thresh in (1, 2, 3):
        y_bin = (y_tr >= thresh).astype(np.int64)
        clf = HistGradientBoostingClassifier(
            max_iter=200,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=min_samples_leaf,
            learning_rate=learning_rate,
            l2_regularization=2.0,
            class_weight="balanced",
            random_state=42,
        )
        clf.fit(x_tr, y_bin)
        estimators.append(clf)

    state["estimators"] = estimators
    state["family"] = "Ordinal HistGradientBoosting"
    state["class_multipliers"] = np.ones(4, dtype=np.float64)
    return state


def fit_extra_trees_multiclass(
    train: pd.DataFrame,
    spec: dict = DEFAULT_SPEC,
    n_estimators: int = 400,
    min_samples_leaf: int = 3,
    max_features: float | str = 0.3,
) -> dict:
    state = fit_state(train, spec)
    x_tr = transform(train, state, impute=True, apply_zscore=False)
    y_tr = train["PN"].to_numpy(dtype=np.int64)

    clf = ExtraTreesClassifier(
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(x_tr, y_tr)
    state["estimator"] = clf
    state["family"] = "Extra Trees"
    state["class_multipliers"] = np.ones(4, dtype=np.float64)
    return state


def predict_proba_classes(model: dict, df: pd.DataFrame) -> np.ndarray:
    fam = model["family"]
    if fam == "Ordinal Logistic Regression":
        x_mat = transform(df, model, impute=True, apply_zscore=True)
        return ordinal_proba_from_binary_models(model["estimators"], x_mat)
    if fam == "Ordinal HistGradientBoosting":
        x_mat = transform(df, model, impute=False, apply_zscore=False)
        return ordinal_proba_from_binary_models(model["estimators"], x_mat)
    x_mat = transform(df, model, impute=True, apply_zscore=False)
    return model["estimator"].predict_proba(x_mat)


def tune_class_multipliers(y_true: np.ndarray, oof_probs: np.ndarray) -> np.ndarray:
    """Coordinate search for class multipliers maximizing Balanced Accuracy."""
    mult = np.ones(4, dtype=np.float64)
    best_score = balanced_accuracy_score(y_true, np.argmax(oof_probs * mult, axis=1))
    grid = np.linspace(0.4, 2.5, 43)

    for _ in range(3):
        for c in range(4):
            best_m = mult[c]
            for val in grid:
                cand = mult.copy()
                cand[c] = val
                score = balanced_accuracy_score(y_true, np.argmax(oof_probs * cand, axis=1))
                if score > best_score:
                    best_score = score
                    best_m = val
            mult[c] = best_m
    return mult


def predict_classes(model: dict, df: pd.DataFrame) -> np.ndarray:
    probs = predict_proba_classes(model, df)
    mult = model.get("class_multipliers", np.ones(4, dtype=np.float64))
    preds = np.argmax(probs * mult, axis=1).astype(np.int64)
    return preds.reshape(-1)

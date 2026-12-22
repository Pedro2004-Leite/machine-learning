"""Training utilities for Task 2: data loading, row filtering, artificial missingness
and explicit adversarial feature attenuation.

Everything here is plain NumPy/pandas/scikit-learn estimators: no Pipeline,
ColumnTransformer, imputers, selectors or calibration objects.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "best_model"))
import utils  # noqa: E402

TARGET = "PN"
SAT_PREFIXES = ("CHL", "DIATO", "DINO", "HAPTO", "GREEN", "PROKAR", "PROCHLO",
                "MICRO", "NANO", "PICO")
LAG_RE = re.compile(r"_(lag)(\d+)$")


def read_data(path):
    """Read the training table, parse Date and sort by date and spatial cluster."""
    path = Path(path)
    df = pd.read_excel(path) if str(path).endswith(".xlsx") else pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values(["Date", "spatial_cluster"], kind="stable").reset_index(drop=True)


def keep_rows(train, cand):
    """Apply the candidate's year/month row filters (used for Q1 drop_years)."""
    drop = cand.get("drop_years", [])
    out = train[~train["Year"].isin(drop)]
    months = cand.get("months")
    if months:
        out = out[pd.to_datetime(out["Date"]).dt.month.isin(list(months))]
    return out


def sample_weights(train, cand, y=None):
    """Class-balanced weights with optional year-2020 and recency adjustments."""
    y = train[TARGET].to_numpy() if y is None else np.asarray(y)
    w = np.ones(len(y))
    if cand.get("balanced", True):
        counts = np.bincount(y, minlength=4).astype(float)
        present = counts > 0
        w = len(y) / (present.sum() * counts[y] + 1e-12)
    if cand.get("w2020", 1.0) != 1.0:
        w = w * np.where(train["Year"].to_numpy() == 2020, cand["w2020"], 1.0)
    rec = cand.get("recency", 1.0)
    if rec != 1.0:
        w = w * rec ** (2020 - train["Year"].to_numpy())
    return w


def _lag_columns(df):
    return [col for col in df.columns if LAG_RE.search(str(col))]


def mask_df(df, cell=0.0, block=0.0, sat_only=True, seed=0):
    """Return a copy of df with extra missing values in lag columns (cell and whole-row masks)."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    lag_cols = _lag_columns(out)
    if sat_only:
        lag_cols = [c for c in lag_cols if any(str(c).startswith(p + "_") for p in SAT_PREFIXES)]
    if cell > 0 and lag_cols:
        vals = out[lag_cols].to_numpy(float)
        vals[rng.random(vals.shape) < cell] = np.nan
        out[lag_cols] = vals
    if block > 0:
        sat_cols = [c for c in _lag_columns(out)
                    if any(str(c).startswith(p + "_") for p in SAT_PREFIXES)]
        rows = rng.random(len(out)) < block
        if rows.any() and sat_cols:
            out.loc[rows, sat_cols] = np.nan
    return out


def _apply_adv_filter(state, x, train, cand):
    """Attenuate features that distinguish recent years (adversarial-year filter).

    For each recent-year indicator (labels mode), a logistic classifier is fitted on the
    training rows only; its normalised absolute coefficients are averaged into a score and
    each feature is scaled by 1 / (1 + strength * score) before storing the scale in state.
    """
    cfg = cand.get("adv_filter")
    if not cfg:
        return x
    if cfg is True:
        cfg = {"mode": "attenuate", "strength": 1.0}
    xadv = np.where(np.isfinite(x), x, 0.0)
    years = train["Year"].to_numpy()
    keep = np.ones(len(years), dtype=bool)
    excl = cfg.get("exclude_classes")
    if excl:
        keep = ~np.isin(train[TARGET].to_numpy(), list(excl))
    if not keep.all():
        xadv = xadv[keep]
        years = years[keep]
    label_mode = cfg.get("labels", "default")
    if label_mode == "default":
        labels = [(years == 2020).astype(int), (years >= 2018).astype(int)]
    elif label_mode == "latest":
        labels = [(years == int(years.max())).astype(int)] if len(years) else []
    elif label_mode == "recent2":
        u = np.sort(np.unique(years))
        labels = [np.isin(years, u[-2:]).astype(int)] if len(u) else []
    elif label_mode == "all":
        u = np.sort(np.unique(years))
        labels = [(years == 2020).astype(int), (years >= 2018).astype(int)]
        if len(u):
            labels.append((years == int(u[-1])).astype(int))
            labels.append(np.isin(years, u[-2:]).astype(int))
    else:
        u = np.sort(np.unique(years))
        labels = ([(years == int(u[-1])).astype(int),
                   (years >= int(u[max(0, len(u) - 2)])).astype(int)] if len(u) else [])
    score = np.zeros(x.shape[1])
    used = 0
    C = float(cfg.get("C", 0.5))
    for lab in labels:
        lab = np.asarray(lab, int)
        if len(np.unique(lab)) < 2:
            continue
        clf = LogisticRegression(C=C, max_iter=2000)
        clf.fit(xadv, lab)
        sc = np.abs(clf.coef_[0])
        score += sc / (sc.max() + 1e-12)
        used += 1
    if used:
        score /= used
    strength = float(cfg.get("strength", 1.0))
    mode = cfg.get("mode", "attenuate")
    if mode == "attenuate":
        func = cfg.get("func", "inv")
        power = float(cfg.get("power", 1.0))
        if func == "exp":
            scale = np.exp(-strength * score)
        elif func == "inv":
            scale = 1.0 / (1.0 + strength * (score ** power))
        elif func == "pow":
            scale = np.clip(1.0 - score, 0.0, 1.0) ** strength
        else:
            scale = 1.0 / (1.0 + strength * score)
    else:
        frac = float(cfg.get("drop_frac", 0.2))
        factor = float(cfg.get("factor", 0.0))
        k = max(1, int(round(frac * x.shape[1])))
        scale = np.ones(x.shape[1])
        scale[np.argsort(-score)[:k]] = factor
    state["adv_scale"] = scale
    return x * scale[None, :]


def _logistic_member(train, cand, seed):
    """Fit one L2 logistic-regression member with ordinal label smoothing and adversarial scaling."""
    spec = dict(utils.DEFAULT_SPEC, **cand.get("spec", {}))
    state = utils.fit_state(train, spec)
    fill = cand.get("fill", True)
    state["fill_default"] = fill
    y = train[TARGET].to_numpy()
    x = utils.transform(train, state, fill=fill)
    x = _apply_adv_filter(state, x, train, cand)
    w = sample_weights(train, cand)
    smooth = float(cand.get("ordinal_smooth", 0.0))
    if smooth > 0:
        xs, ys, ws = [x], [y], [w]
        for shift in (-1, 1):
            y2 = y + shift
            ok = (y2 >= 0) & (y2 <= 3)
            xs.append(x[ok]); ys.append(y2[ok]); ws.append(w[ok] * smooth)
        x, y, w = np.vstack(xs), np.concatenate(ys), np.concatenate(ws)
    p = cand.get("params", {})
    est = LogisticRegression(C=p.get("C", 1.0), max_iter=5000, penalty="l2", solver="lbfgs")
    est.fit(x, y, sample_weight=w)
    return {"kind": "proba", "state": state, "fill": fill, "estimators": [est],
            "log_offset": np.zeros(4), "decision": cand.get("decision", "offset"),
            "alpha": cand.get("alpha", 1.0)}


def fit(train, cand, seed=0):
    """Fit an ensemble (bag of identical candidates with member seeds) or one logistic member."""
    seed = seed + int(cand.get("seed_offset", 0))
    train = keep_rows(train, cand)
    if cand["algo"] == "ensemble":
        members = [fit(train, m, seed=(seed + i if cand.get("member_seeds") else seed))
                   for i, m in enumerate(cand["members"])]
        return {"kind": "ensemble", "members": members,
                "weights": list(cand.get("weights", [1.0] * len(members))),
                "log_offset": np.zeros(4)}
    if cand["algo"] != "logreg":
        raise ValueError(f"unsupported candidate algorithm for final model: {cand['algo']}")
    return _logistic_member(train, cand, seed)


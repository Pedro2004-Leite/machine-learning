"""Feature construction and decision rule for Task 2 (PN class), shared by training_code/ and my_model.py.

Every row of the data already carries the readings of the day (lag0) and of the 45 previous days (lag1..lag45),
so each row is predicted on its own. The data matrix is built explicitly from those columns:

* satellite variables (CHL and the functional/size groups) are log-transformed and summarised per lag window with
  NaN-aware means, plus the most recent available value and its age; this turns ~85% missing at lag0 into ~2%;
* SST and UI (never missing in training, but may be in the test) get window means, trends and spread;
* log-ratios between groups (diatoms vs CHL, micro vs pico, diatoms vs dinoflagellates), seasonality (cos/sin of
  the day of the year) and one-hot spatial cluster;
* optional feature blocks requested by the spec: climatology anomalies per (cluster, day of year) learned from the
  training rows, cluster x seasonality interactions, least-squares slopes over the lags, persistence of high values
  above training percentiles, and availability fractions of the satellite lags;
* whatever is still missing is filled with the training median of that feature (learned in fit_state, stored in
  model.pkl) and, for the satellite blocks, a 0/1 "no data in the window" indicator is added.

Plain-dict state (saved in model.pkl):
    "spec"      feature configuration
    "names"     feature names, in column order
    "medians"   training median of each feature (fills NaN)
    "mean","std" z-score of each column, fitted on the training rows (only used by models with spec["zscore"])
    "clusters"  spatial clusters (one-hot columns)
    "estimator" fitted classifier (or "estimators", a list averaged)
    "log_offset" per-class additive offsets applied to log-probabilities before argmax (explicit post-processing)
"""

import warnings

import numpy as np
from scipy.special import ndtri
import pandas as pd

N_LAGS = 45
LOG_VARS = ["CHL", "DIATO", "DINO", "HAPTO", "GREEN", "PROKAR", "PROCHLO", "MICRO"]   # NANO == HAPTO, PICO ~ GREEN
UNC_VARS = ["CHL_uncertainty"]
WINDOWS = {"w0_3": (0, 3), "w4_10": (4, 10), "w11_20": (11, 20), "w21_45": (21, 45), "all": (0, 45)}
RATIOS = [("DIATO", "CHL"), ("MICRO", "CHL"), ("DIATO", "DINO"), ("MICRO", "GREEN"), ("DINO", "CHL"),
          ("HAPTO", "CHL"), ("PROKAR", "CHL")]
CLUSTERS = [0, 1, 2, 3, 4, 5]
EPS = 1e-3

CLIM_VARS = ["logDIATO_all", "logHAPTO_all", "logGREEN_all", "logCHL_all", "logMICRO_all", "logDINO_all",
             "logDIATO_w0_3", "logHAPTO_w0_3", "logCHL_w0_3", "SST_last", "UI_last", "UI_w0_3"]
PERSIST_VARS = LOG_VARS + ["SST", "UI"]

DEFAULT_SPEC = {
    "log_vars": LOG_VARS,
    "windows": ["w0_3", "w4_10", "w11_20", "w21_45", "all"],
    "last": True,          # most recent available value and its age (days)
    "trend": True,         # w0_3 - w11_20 for the satellite variables
    "ratios": False,
    "unc": False,          # CHL_uncertainty window means
    "sst_ui": True,
    "season": True,
    "cluster": True,
    "indicators": True,    # 0/1 "no satellite data in window" columns
    "zscore": True,
    "poly": False,         # squares and pairwise products of the summary features in POLY_BASE
    "stats": False,        # spread / extremes of the log satellite variables over all 45 lags
    "ewma": False,         # exponentially decay-weighted means of the log satellite variables
    "extra_ratios": False, # additional functional-group ratios
    "ui_extra": False,     # UI extremes and fraction of positive readings
    "anom": False,         # anomalies vs (cluster, day-of-year) climatology learned on training rows
    "cluster_season": False,
    "slope": False,        # least-squares slope over lags instead of a simple difference
    "persist": False,      # number of days above training p75 / p90 of each variable
    "avail": False,        # fraction of available satellite lags
    "upwell_relax": False,  # upwelling then relaxation features
    "phenology": False,     # spring-bloom timing / phase features
    "diatom_succession": False,  # DIATO/CHL slope and acceleration
    "missing_pattern": False,    # missing-by-window patterns as signal
    "thermal": False,       # SST heating rate, weekly anomaly, days above thresholds
    "target_clim": False,   # cluster x month target encoding learned on training rows
    "season_interact": False,    # warm-season x feature interactions
    "time_trend": False,    # calendar-year trend feature
    "cluster_norm": False,  # z-score each feature within spatial cluster
    "rank_transform": False,  # empirical quantile/rank transform of features
    "clip_value": None,     # clip z-scored features to +/- clip_value
    "season_harmonics": None,  # add Fourier harmonics up to this order
    "lowrank_k": None,      # low-rank SVD coefficients of the 46 lags
    "multiscale_only": False,  # multi-scale aggregate feature representation
    "self_norm": False,     # within-row self-normalised shape features
    "self_norm_only": False,
    "cluster_pool_lambda": None,  # partial pooling cluster x feature deviations
    "clim_all": None,       # "addon" or "replace" full climatology anomalies cluster x month
    "quantile_normal": False,  # quantile normal transform
    "drop_tokens": None,    # drop feature name substrings
    "bloom_persistence": False,  # sustained bloom features (DIATO/CHL ratio persistence)
    "pft_residual": False,  # composition residuals given CHL/SST/season
    "thermal_bloom": False,  # SST/CHL thermal load interactions
    "basis_lags": None,     # smooth log-lag basis {"mode":"replace"/"addon","vars":[...],"n_basis":6}
    "raw_lags": False,      # raw 46 lags per variable replacing summaries
}

EWMA_DECAY = 0.9
EXTRA_RATIOS = [("DIATO", "GREEN"), ("HAPTO", "GREEN"), ("DIATO", "HAPTO")]

POLY_BASE = ["logDIATO_all", "logHAPTO_all", "logGREEN_all", "logMICRO_all", "logCHL_all",
             "logDIATO_w0_3", "logHAPTO_w0_3", "logGREEN_w0_3", "logCHL_w0_3",
             "UI_all", "UI_w0_3", "SST_last", "cos1", "sin1", "cluster_4", "cluster_5"]


def _lag_matrix(df, var, lo=0, hi=N_LAGS):
    """(n_rows, hi-lo+1) float matrix of var_lag{lo..hi}; a missing column gives NaN."""
    cols = []
    for lag in range(lo, hi + 1):
        name = f"{var}_lag{lag}"
        cols.append(pd.to_numeric(df[name], errors="coerce").to_numpy(float) if name in df else
                    np.full(len(df), np.nan))
    return np.column_stack(cols)


def _nanmean(m):
    count = np.isfinite(m).sum(axis=1)
    total = np.where(np.isfinite(m), m, 0.0).sum(axis=1)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def _nanstd(m):
    mu = _nanmean(m)
    count = np.isfinite(m).sum(axis=1)
    dev = np.where(np.isfinite(m), (m - mu[:, None]) ** 2, 0.0).sum(axis=1)
    return np.where(count > 1, np.sqrt(dev / np.maximum(count - 1, 1)), np.nan)


def _last(m):
    """Most recent available value (lowest lag) and its lag; NaN if none."""
    ok = np.isfinite(m)
    has = ok.any(axis=1)
    first = np.argmax(ok, axis=1)
    value = np.where(has, m[np.arange(len(m)), first], np.nan)
    age = np.where(has, first.astype(float), np.nan)
    return value, age


def _slope(m):
    """Least-squares slope of each row against lag index, using finite entries only."""
    ok = np.isfinite(m)
    t = np.arange(m.shape[1], dtype=float)[None, :]
    count = ok.sum(axis=1).astype(float)
    sv = np.where(ok, m, 0.0).sum(axis=1)
    st = np.where(ok, t, 0.0).sum(axis=1)
    stt = np.where(ok, t * t, 0.0).sum(axis=1)
    svt = np.where(ok, t * m, 0.0).sum(axis=1)
    denom = count * stt - st * st
    num = count * svt - st * sv
    good = (count >= 3) & (denom > 1e-12)
    return np.where(good, num / np.maximum(denom, 1e-12), np.nan)


def _base_raw_features(df, spec):
    cols, names, is_ind = [], [], []

    def add(values, name, indicator=False):
        cols.append(np.asarray(values, float)); names.append(name); is_ind.append(indicator)

    logs = {}
    for var in spec["log_vars"]:
        m = np.log(np.clip(_lag_matrix(df, var), 0, None) + EPS)
        logs[var] = m
        win = {}
        for w in spec["windows"]:
            lo, hi = WINDOWS[w]
            win[w] = _nanmean(m[:, lo:hi + 1])
            add(win[w], f"log{var}_{w}")
            if spec["indicators"] and var in ("CHL", "DIATO") and w in ("w0_3", "w4_10"):
                add(np.isnan(win[w]).astype(float), f"nodata_{var}_{w}", True)
        if spec["last"]:
            value, age = _last(m)
            add(value, f"log{var}_last"); add(age, f"{var}_age")
        if spec["trend"] and "w0_3" in win and "w11_20" in win:
            add(win["w0_3"] - win["w11_20"], f"log{var}_trend")
    if spec.get("stats", False) and spec["log_vars"]:
        for var in spec["log_vars"]:
            m = logs[var]
            add(_nanstd(m), f"log{var}_std")
            add(np.nanmax(np.where(np.isfinite(m), m, -np.inf), axis=1), f"log{var}_max")
            add(np.nanmin(np.where(np.isfinite(m), m, np.inf), axis=1), f"log{var}_min")
    if spec.get("ewma", False) and spec["log_vars"]:
        decay = EWMA_DECAY ** np.arange(N_LAGS + 1, dtype=float)
        for var in spec["log_vars"]:
            m = logs[var]
            w = np.where(np.isfinite(m), decay[None, :], 0.0)
            s = np.where(np.isfinite(m), m, 0.0)
            add(np.where(w.sum(axis=1) > 0, (s * w).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-12), np.nan),
                f"log{var}_ewma")
    if spec.get("extra_ratios", False):
        for a, b in EXTRA_RATIOS:
            if a in logs and b in logs:
                add(_nanmean(logs[a]) - _nanmean(logs[b]), f"r_{a}_{b}_all")
                add(_nanmean(logs[a][:, :11]) - _nanmean(logs[b][:, :11]), f"r_{a}_{b}_w0_10")
    if spec.get("ui_extra", False):
        ui = _lag_matrix(df, "UI")
        add(np.nanmax(ui, axis=1), "UI_max")
        add(np.nanmin(ui, axis=1), "UI_min")
        finite = np.isfinite(ui)
        add(np.where(finite, (ui > 0.5), 0.0).sum(axis=1) / np.maximum(finite.sum(axis=1), 1), "UI_frac_gt05")
        add((_nanmean(ui[:, :11]) * _nanmean(logs["DIATO"][:, :11])) if "DIATO" in logs else np.nan * ui[:, 0],
            "UIw0_10_x_DIATO")
    if spec["ratios"]:
        for a, b in RATIOS:
            if a in logs and b in logs:
                add(_nanmean(logs[a]) - _nanmean(logs[b]), f"r_{a}_{b}_all")
                add(_nanmean(logs[a][:, :11]) - _nanmean(logs[b][:, :11]), f"r_{a}_{b}_w0_10")
    if spec["unc"]:
        for var in UNC_VARS:
            m = _lag_matrix(df, var)
            add(_nanmean(m[:, :11]), f"{var}_w0_10"); add(_nanmean(m), f"{var}_all")
    if spec["sst_ui"]:
        sst = _lag_matrix(df, "SST")
        add(_last(sst)[0], "SST_last")
        add(_nanmean(sst[:, :8]), "SST_w0_7"); add(_nanmean(sst[:, 8:46]), "SST_w8_45")
        add(_nanmean(sst[:, :8]) - _nanmean(sst[:, 8:46]), "SST_trend")
        add(_nanstd(sst), "SST_std")
        ui = _lag_matrix(df, "UI")
        add(_last(ui)[0], "UI_last")
        for lo, hi in ((0, 3), (4, 10), (11, 20), (21, 45)):
            add(_nanmean(ui[:, lo:hi + 1]), f"UI_w{lo}_{hi}")
        add(_nanmean(np.clip(ui[:, :16], 0, None)), "UIpos_w0_15")
        add(_nanstd(ui), "UI_std")
    if spec["season"]:
        day = pd.to_datetime(df["Date"]).dt.dayofyear.to_numpy(float)
        angle = 2 * np.pi * day / 365.0
        add(np.cos(angle), "cos1"); add(np.sin(angle), "sin1")
        add(np.cos(2 * angle), "cos2"); add(np.sin(2 * angle), "sin2")
    if spec["cluster"]:
        cl = pd.to_numeric(df["spatial_cluster"], errors="coerce").to_numpy(float)
        for c in CLUSTERS:
            add((cl == c).astype(float), f"cluster_{c}", True)
    if spec.get("poly", False):
        index = {n: i for i, n in enumerate(names)}
        bases = [index[n] for n in POLY_BASE if n in index]
        for a in range(len(bases)):
            va = cols[bases[a]]
            add(va * va, f"sq_{names[bases[a]]}")
            for b in range(a + 1, len(bases)):
                add(va * cols[bases[b]], f"x_{names[bases[a]]}_{names[bases[b]]}")
    return np.column_stack(cols), names, np.array(is_ind)


def _multiscale_features(df, spec):
    ms_vars = list(LOG_VARS) + ["SST", "UI", "CHL_uncertainty"]
    cols, names, is_ind = [], [], []

    def add(values, name, indicator=False):
        cols.append(np.asarray(values, float)); names.append(name); is_ind.append(indicator)

    for var in ms_vars:
        m = _lag_matrix(df, var).astype(float)
        if var in LOG_VARS or var == "CHL_uncertainty":
            m = np.log(np.clip(m, 0, None) + EPS)
        for wname, (lo, hi) in (("w0_7", (0, 7)), ("w8_21", (8, 21)), ("w22_45", (22, 45))):
            sub = m[:, lo:hi + 1]
            fin = np.isfinite(sub)
            add(_nanmean(sub), f"ms_{var}_{wname}_mean")
            add(np.where(fin.any(axis=1), np.nanmax(np.where(fin, sub, -np.inf), axis=1), np.nan),
                f"ms_{var}_{wname}_max")
            add(_slope(sub), f"ms_{var}_{wname}_slope")
            add(_last(sub)[0], f"ms_{var}_{wname}_last")
            add(fin.sum(axis=1).astype(float), f"ms_{var}_{wname}_nvalid")
    if spec.get("season", True):
        day = pd.to_datetime(df["Date"]).dt.dayofyear.to_numpy(float)
        angle = 2 * np.pi * day / 365.0
        add(np.cos(angle), "cos1"); add(np.sin(angle), "sin1")
        add(np.cos(2 * angle), "cos2"); add(np.sin(2 * angle), "sin2")
    if spec.get("cluster", True):
        cl = pd.to_numeric(df["spatial_cluster"], errors="coerce").to_numpy(float)
        for c in CLUSTERS:
            add((cl == c).astype(float), f"cluster_{c}", True)
    return np.column_stack(cols), names, np.array(is_ind)

def _self_norm_features(df, spec):
    sn_vars = list(LOG_VARS) + ["SST", "UI"]
    cols, names, is_ind = [], [], []

    def add(values, name, indicator=False):
        cols.append(np.asarray(values, float)); names.append(name); is_ind.append(indicator)

    for var in sn_vars:
        m = _lag_matrix(df, var).astype(float)
        if var in LOG_VARS:
            m = np.log(np.clip(m, 0, None) + EPS)
        fin = np.isfinite(m)
        n = m.shape[0]
        mu = _nanmean(m)
        sd = _nanstd(m)
        sd_safe = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0)
        med = np.array([np.nanmedian(m[i][fin[i]]) if fin[i].any() else np.nan for i in range(n)])
        rmean = _nanmean(m[:, :8])
        rmax = np.where(fin[:, :8].any(1), np.nanmax(np.where(fin[:, :8], m[:, :8], -np.inf), axis=1), np.nan)
        last = _last(m)[0]
        add((last - mu) / sd_safe, f"sn_{var}_z_last")
        add((rmean - mu) / sd_safe, f"sn_{var}_z_recent")
        add((_nanmean(m[:, 8:22]) - mu) / sd_safe, f"sn_{var}_z_mid")
        add((_nanmean(m[:, 22:46]) - mu) / sd_safe, f"sn_{var}_z_old")
        pct = np.full(n, np.nan)
        for i in range(n):
            if fin[i].any() and np.isfinite(last[i]):
                pct[i] = float((m[i][fin[i]] <= last[i]).mean())
        add(pct, f"sn_{var}_pct_last")
        add((rmax - med) / sd_safe, f"sn_{var}_recent_max_z")
    if spec.get("season", True):
        day = pd.to_datetime(df["Date"]).dt.dayofyear.to_numpy(float)
        angle = 2 * np.pi * day / 365.0
        add(np.cos(angle), "cos1"); add(np.sin(angle), "sin1")
        add(np.cos(2 * angle), "cos2"); add(np.sin(2 * angle), "sin2")
    if spec.get("cluster", True):
        cl = pd.to_numeric(df["spatial_cluster"], errors="coerce").to_numpy(float)
        for c in CLUSTERS:
            add((cl == c).astype(float), f"cluster_{c}", True)
    return np.column_stack(cols), names, np.array(is_ind)

def _basis_matrix(n_basis):
    lags = np.arange(46, dtype=float)
    u = np.log1p(lags) / np.log1p(45.0)
    centers = np.linspace(0.0, 1.0, int(n_basis))
    sigma = 0.22
    phi = np.exp(-0.5 * ((u[None, :] - centers[:, None]) / sigma) ** 2)
    phi = phi / np.maximum(phi.sum(axis=0, keepdims=True), 1e-12)  # partition of unity over basis
    return phi  # (n_basis, 46)

def _basis_lag_block(df, spec, vars_=None, n_basis=None):
    cfg = spec.get("basis_lags", {}) or {}
    if vars_ is None:
        vars_ = cfg.get("vars") or (list(LOG_VARS) + ["CHL_uncertainty", "SST", "UI"])
    if n_basis is None:
        n_basis = int(cfg.get("n_basis", 6))
    phi = _basis_matrix(n_basis)
    cols, names, is_ind = [], [], []
    for var in vars_:
        m = _lag_matrix(df, var).astype(float)
        if var in LOG_VARS or var == "CHL_uncertainty":
            m = np.log(np.clip(m, 0, None) + EPS)
        ok = np.isfinite(m)
        mv = np.where(ok, m, 0.0)
        for b in range(n_basis):
            w = phi[b]
            denom = ok @ w
            num = mv @ w
            feat = np.where(denom > 1e-9, num / np.maximum(denom, 1e-9), np.nan)
            obs = denom / max(float(w.sum()), 1e-9)
            cols.append(feat); names.append(f"bl_{var}_b{b}"); is_ind.append(False)
            cols.append(obs); names.append(f"bl_{var}_obs{b}"); is_ind.append(False)
    return np.column_stack(cols), names, np.array(is_ind)

def _basis_replace_features(df, spec):
    x, names, ind = _basis_lag_block(df, spec)
    cols = [x[:, j] for j in range(x.shape[1])]; nms = list(names); inds = list(ind)
    if spec.get("season", True):
        day = pd.to_datetime(df["Date"]).dt.dayofyear.to_numpy(float)
        ang = 2 * np.pi * day / 365.0
        for nm, v in (("cos1", np.cos(ang)), ("sin1", np.sin(ang)), ("cos2", np.cos(2*ang)), ("sin2", np.sin(2*ang))):
            cols.append(v); nms.append(nm); inds.append(False)
    if spec.get("cluster", True):
        cl = pd.to_numeric(df["spatial_cluster"], errors="coerce").to_numpy(float)
        for c in CLUSTERS:
            cols.append((cl == c).astype(float)); nms.append(f"cluster_{c}"); inds.append(True)
    return np.column_stack(cols), nms, np.array(inds)

def _raw_lag_replace_features(df, spec):
    vars_ = list(LOG_VARS) + ["SST", "UI"]
    cols, names, is_ind = [], [], []
    for var in vars_:
        m = _lag_matrix(df, var).astype(float)
        if var in LOG_VARS:
            m = np.log(np.clip(m, 0, None) + EPS)
        for k in range(46):
            cols.append(m[:, k]); names.append(f"raw_{var}_lag{k}"); is_ind.append(False)
    if spec.get("season", True):
        day = pd.to_datetime(df["Date"]).dt.dayofyear.to_numpy(float)
        ang = 2 * np.pi * day / 365.0
        for nm, v in (("cos1", np.cos(ang)), ("sin1", np.sin(ang)), ("cos2", np.cos(2*ang)), ("sin2", np.sin(2*ang))):
            cols.append(v); names.append(nm); is_ind.append(False)
    if spec.get("cluster", True):
        cl = pd.to_numeric(df["spatial_cluster"], errors="coerce").to_numpy(float)
        for c in CLUSTERS:
            cols.append((cl == c).astype(float)); names.append(f"cluster_{c}"); is_ind.append(True)
    return np.column_stack(cols), names, np.array(is_ind)

def _learn_extra_stats(train, spec, base_x, base_names):
    """Statistics of the optional feature blocks, learned only from the training rows."""
    stats = {}
    if spec.get("anom", False):
        idx = [base_names.index(n) for n in CLIM_VARS if n in base_names]
        cnames = [n for n in CLIM_VARS if n in base_names]
        values = base_x[:, idx]
        doy = pd.to_datetime(train["Date"]).dt.dayofyear.to_numpy(int)
        doy = np.clip(doy, 1, 366)
        cl = pd.to_numeric(train["spatial_cluster"], errors="coerce").to_numpy(float)
        n_feat = len(cnames)
        n_c = len(CLUSTERS) + 1          # last row = global fallback
        clim_mean = np.full((n_c, 366, n_feat), np.nan)
        clim_std = np.full((n_c, 366, n_feat), np.nan)
        global_mean = np.nanmean(values, axis=0)
        global_std = np.nanstd(values, axis=0)
        global_mean = np.where(np.isfinite(global_mean), global_mean, 0.0)
        global_std = np.where(np.isfinite(global_std) & (global_std > 1e-9), global_std, 1.0)
        for c in range(n_c):
            mask_c = np.ones(len(train), dtype=bool) if c == len(CLUSTERS) else (cl == CLUSTERS[c])
            vc, dc = values[mask_c], doy[mask_c]
            for d in range(1, 367):
                diff = np.abs(dc - d)
                diff = np.minimum(diff, 366 - diff)
                sel = diff <= 15
                if sel.sum() >= 5:
                    sub = vc[sel]
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        mu = np.nanmean(sub, axis=0)
                        sd = np.nanstd(sub, axis=0)
                    fill_mu = np.isfinite(mu)
                    clim_mean[c, d - 1, fill_mu] = mu[fill_mu]
                    fill_sd = np.isfinite(sd) & (sd > 1e-9)
                    clim_std[c, d - 1, fill_sd] = sd[fill_sd]
        for c in range(n_c):
            miss_mu = ~np.isfinite(clim_mean[c])
            miss_sd = ~np.isfinite(clim_std[c])
            clim_mean[c][miss_mu] = np.broadcast_to(global_mean, (366, n_feat))[miss_mu]
            clim_std[c][miss_sd] = np.broadcast_to(global_std, (366, n_feat))[miss_sd]
        stats["clim_vars"] = cnames
        stats["clim_mean"] = clim_mean
        stats["clim_std"] = np.where(clim_std > 1e-9, clim_std, 1.0)
    if spec.get("persist", False):
        thr75, thr90 = [], []
        for var in PERSIST_VARS:
            if var in LOG_VARS:
                m = np.log(np.clip(_lag_matrix(train, var), 0, None) + EPS)
            else:
                m = _lag_matrix(train, var)
            finite = m[np.isfinite(m)]
            if finite.size == 0:
                thr75.append(0.0); thr90.append(0.0)
            else:
                thr75.append(float(np.percentile(finite, 75)))
                thr90.append(float(np.percentile(finite, 90)))
        stats["persist_vars"] = list(PERSIST_VARS)
        stats["persist_p75"] = np.asarray(thr75, float)
        stats["persist_p90"] = np.asarray(thr90, float)
    if spec.get("phenology", False):
        chl = _lag_matrix(train, "CHL")
        finite = chl[np.isfinite(chl)]
        stats["pheno_thresh"] = float(np.percentile(finite, 60)) if finite.size else 0.0
    if spec.get("thermal", False):
        sst = _lag_matrix(train, "SST")
        finite = sst[np.isfinite(sst)]
        stats["sst_p75"] = float(np.percentile(finite, 75)) if finite.size else 0.0
        stats["sst_p90"] = float(np.percentile(finite, 90)) if finite.size else 0.0
        last = _last(sst)[0]
        doy = pd.to_datetime(train["Date"]).dt.dayofyear.to_numpy(int)
        week = np.clip((np.clip(doy, 1, 366) - 1) // 7, 0, 52)
        cl = pd.to_numeric(train["spatial_cluster"], errors="coerce").to_numpy(float)
        n_c = len(CLUSTERS) + 1
        wmean = np.full((n_c, 53), np.nan)
        wstd = np.full((n_c, 53), np.nan)
        g_mu = np.nanmean(last) if np.isfinite(last).any() else 0.0
        g_sd = np.nanstd(last) if np.isfinite(last).any() else 1.0
        if not np.isfinite(g_sd) or g_sd <= 1e-9:
            g_sd = 1.0
        for c in range(n_c):
            mask_c = np.ones(len(train), dtype=bool) if c == len(CLUSTERS) else (cl == CLUSTERS[c])
            lc, wc = last[mask_c], week[mask_c]
            for w in range(53):
                sel = wc == w
                if sel.sum() >= 5:
                    vals = lc[sel]
                    vals = vals[np.isfinite(vals)]
                    if vals.size >= 5:
                        wmean[c, w] = vals.mean()
                        wstd[c, w] = vals.std() if vals.std() > 1e-9 else 1.0
        wmean = np.where(np.isfinite(wmean), wmean, g_mu)
        wstd = np.where(np.isfinite(wstd), wstd, g_sd)
        stats["sst_wmean"] = wmean
        stats["sst_wstd"] = wstd
    if spec.get("lowrank_k", None):
        lr_vars = list(spec.get("lowrank_vars") or (list(LOG_VARS) + ["SST", "UI"]))
        k_modes = 5
        modes_all, means, stds, colmeans = [], [], [], []
        for var in lr_vars:
            m = _lag_matrix(train, var).astype(float)
            if var in LOG_VARS:
                m = np.log(np.clip(m, 0, None) + EPS)
            fin = np.isfinite(m)
            mu = float(np.nanmean(m[fin])) if fin.any() else 0.0
            sd = float(np.nanstd(m[fin])) if fin.any() else 1.0
            if not np.isfinite(sd) or sd <= 1e-9:
                sd = 1.0
            ms = (m - mu) / sd
            cm = np.zeros(m.shape[1])
            for j in range(m.shape[1]):
                col = ms[:, j]
                colf = col[np.isfinite(col)]
                cm[j] = colf.mean() if colf.size else 0.0
            filled = np.where(np.isfinite(ms), ms, cm[None, :])
            miss = ~np.isfinite(ms)
            for _ in range(5):
                U, S, Vt = np.linalg.svd(filled, full_matrices=False)
                r = min(k_modes, len(S))
                low = (U[:, :r] * S[:r]) @ Vt[:r]
                if miss.any():
                    filled[miss] = low[miss]
            U, S, Vt = np.linalg.svd(filled, full_matrices=False)
            r = min(k_modes, Vt.shape[0])
            cur = np.zeros((k_modes, Vt.shape[1]))
            cur[:r] = Vt[:r]
            modes_all.append(cur)
            means.append(mu); stds.append(sd); colmeans.append(cm)
        stats["lr_vars"] = lr_vars
        stats["lr_modes"] = np.stack(modes_all, axis=0)
        stats["lr_mean"] = np.asarray(means, float)
        stats["lr_std"] = np.asarray(stds, float)
        stats["lr_colmean"] = np.stack(colmeans, axis=0)
    if spec.get("bloom_persistence", False):
        d = np.log(np.clip(_lag_matrix(train, "DIATO"), 0, None) + EPS)
        c = np.log(np.clip(_lag_matrix(train, "CHL"), 0, None) + EPS)
        ratio = d - c
        fin = ratio[np.isfinite(ratio)]
        stats["bp_ratio_p75"] = float(np.percentile(fin, 75)) if fin.size else 0.0
        stats["bp_ratio_p50"] = float(np.percentile(fin, 50)) if fin.size else 0.0
        d_fin = d[np.isfinite(d)]
        stats["bp_diato_p75"] = float(np.percentile(d_fin, 75)) if d_fin.size else 0.0
    if spec.get("pft_residual", False):
        preds = ["logCHL_all", "SST_last", "cos1", "sin1", "cos2", "sin2"]
        okp = [n for n in preds if n in base_names]
        if len(okp) >= 2:
            Xp = base_x[:, [base_names.index(n) for n in okp]]
            coefs = {}; inter = {}
            for var in LOG_VARS:
                tgt = f"log{var}_all"
                if tgt not in base_names or var == "CHL":
                    continue
                yv = base_x[:, base_names.index(tgt)]
                ok = np.isfinite(yv) & np.isfinite(Xp).all(axis=1)
                if ok.sum() >= 20:
                    A = np.column_stack([Xp[ok], np.ones(ok.sum())])
                    sol, *_ = np.linalg.lstsq(A, yv[ok], rcond=None)
                    coefs[var] = sol[:-1]; inter[var] = float(sol[-1])
            stats["pft_pred_cols"] = okp
            stats["pft_coefs"] = coefs
            stats["pft_inter"] = inter
    if spec.get("thermal_bloom", False):
        def col(nm):
            return base_x[:, base_names.index(nm)] if nm in base_names else np.full(len(train), np.nan)
        sst = col("SST_last"); chl = col("logCHL_all")
        for nm, arr in (("tb_sst", sst), ("tb_chl", chl)):
            fin = arr[np.isfinite(arr)]
            stats[nm + "_p75"] = float(np.percentile(fin, 75)) if fin.size else 0.0
            stats[nm + "_p90"] = float(np.percentile(fin, 90)) if fin.size else 0.0
    if spec.get("target_clim", False):
        y = pd.to_numeric(train["PN"], errors="coerce").to_numpy(int)
        cl = pd.to_numeric(train["spatial_cluster"], errors="coerce").to_numpy(float)
        month = pd.to_datetime(train["Date"]).dt.month.to_numpy(int)
        n_c = len(CLUSTERS) + 1
        prior = np.bincount(y, minlength=4).astype(float)
        prior = prior / max(prior.sum(), 1.0)
        counts = np.zeros((n_c, 12, 4), float)
        for c in range(n_c):
            mask_c = np.ones(len(train), dtype=bool) if c == len(CLUSTERS) else (cl == CLUSTERS[c])
            for m in range(1, 13):
                sel = mask_c & (month == m)
                if sel.any():
                    counts[c, m - 1] = np.bincount(y[sel], minlength=4)
        alpha = float(spec.get("target_alpha", 10.0))
        ncell = counts.sum(axis=2, keepdims=True)
        table = (counts + alpha * prior[None, None, :]) / (ncell + alpha)
        stats["target_counts"] = counts
        stats["target_table"] = table
        stats["target_prior"] = prior
        stats["target_alpha"] = alpha
    return stats


def _extra_features(df, spec, base_x, base_names, stats, target_loo=None):
    cols = [base_x[:, j] for j in range(base_x.shape[1])]
    names = list(base_names)
    is_ind = [False] * base_x.shape[1]

    def add(values, name, indicator=False):
        cols.append(np.asarray(values, float)); names.append(name); is_ind.append(indicator)

    if spec.get("cluster_season", False):
        day = pd.to_datetime(df["Date"]).dt.dayofyear.to_numpy(float)
        angle = 2 * np.pi * day / 365.0
        harm = {"cos1": np.cos(angle), "sin1": np.sin(angle),
                "cos2": np.cos(2 * angle), "sin2": np.sin(2 * angle)}
        cl = pd.to_numeric(df["spatial_cluster"], errors="coerce").to_numpy(float)
        for c in CLUSTERS:
            one = (cl == c).astype(float)
            for hname, hv in harm.items():
                add(one * hv, f"cluster_{c}_x_{hname}")
    if spec.get("slope", False):
        for var in spec["log_vars"]:
            m = np.log(np.clip(_lag_matrix(df, var), 0, None) + EPS)
            add(_slope(m[:, :21]), f"log{var}_slope0_20")
            add(_slope(m[:, :46]), f"log{var}_slope0_45")
        for var in ("SST", "UI"):
            m = _lag_matrix(df, var)
            add(_slope(m[:, :21]), f"{var}_slope0_20")
            add(_slope(m[:, :46]), f"{var}_slope0_45")
    if spec.get("persist", False):
        vars_ = stats.get("persist_vars", PERSIST_VARS)
        p75 = np.asarray(stats.get("persist_p75"), float)
        p90 = np.asarray(stats.get("persist_p90"), float)
        for j, var in enumerate(vars_):
            if var in LOG_VARS:
                m = np.log(np.clip(_lag_matrix(df, var), 0, None) + EPS)
            else:
                m = _lag_matrix(df, var)
            finite = np.isfinite(m)
            add(np.where(finite & (m > p75[j]), 1.0, 0.0).sum(axis=1), f"{var}_n_above_p75")
            add(np.where(finite & (m > p90[j]), 1.0, 0.0).sum(axis=1), f"{var}_n_above_p90")
    if spec.get("avail", False):
        for var in spec["log_vars"]:
            m = _lag_matrix(df, var)
            finite = np.isfinite(m)
            add(finite.mean(axis=1), f"{var}_avail_all")
            add(finite[:, :11].mean(axis=1), f"{var}_avail_w0_10")
    if spec.get("anom", False) and "clim_mean" in stats:
        cnames = stats.get("clim_vars", [])
        cm = np.asarray(stats["clim_mean"], float)
        cs = np.asarray(stats["clim_std"], float)
        doy = np.clip(pd.to_datetime(df["Date"]).dt.dayofyear.to_numpy(int), 1, 366) - 1
        cl = pd.to_numeric(df["spatial_cluster"], errors="coerce").to_numpy(float)
        n_c = cm.shape[0]
        cidx = np.full(len(df), n_c - 1, dtype=int)
        for c in CLUSTERS:
            cidx[cl == c] = c
        for j, name in enumerate(cnames):
            if name not in base_names:
                continue
            v = base_x[:, base_names.index(name)]
            mu = cm[cidx, doy, j]
            sd = cs[cidx, doy, j]
            add((v - mu) / sd, f"anom_{name}")
    if spec.get("upwell_relax", False):
        ui = _lag_matrix(df, "UI")
        finite = np.isfinite(ui)
        pos = np.where(finite & (ui > 0), 1.0, 0.0)
        npos = pos[:, 4:21].sum(axis=1)
        old_up = pos[:, 4:21].sum(axis=1) / np.maximum(finite[:, 4:21].sum(axis=1), 1)
        relax = _nanmean(ui[:, 6:21]) - _nanmean(ui[:, :6])
        add(npos, "ui_npos_4_20")
        add(relax, "ui_relax_6_20_minus_0_5")
        add(old_up * relax, "ui_oldpos_x_relax")
    if spec.get("phenology", False):
        chl = _lag_matrix(df, "CHL")
        th = stats.get("pheno_thresh", 0.0)
        above = np.isfinite(chl) & (chl > th)
        has = above.any(axis=1)
        first = np.argmax(above, axis=1).astype(float)
        add(np.where(has, first, 46.0), "pheno_days_since_first_bloom")
        add(has.astype(float), "pheno_bloom_now")
        add(above[:, :6].mean(axis=1), "pheno_above_frac_w0_5")
        lc = np.log(np.clip(chl, 0, None) + EPS)
        diff = _nanmean(lc[:, :4]) - _nanmean(lc[:, 11:21])
        add(diff, "pheno_phase_diff")
        add(np.where(has, np.sign(diff), 0.0), "pheno_phase_sign")
    if spec.get("diatom_succession", False):
        d = np.log(np.clip(_lag_matrix(df, "DIATO"), 0, None) + EPS)
        c = np.log(np.clip(_lag_matrix(df, "CHL"), 0, None) + EPS)
        ratio = d - c
        add(_slope(ratio[:, :46]), "ds_ratio_slope0_45")
        add(_slope(ratio[:, :21]), "ds_ratio_slope0_20")
        r03 = _nanmean(ratio[:, :4])
        r410 = _nanmean(ratio[:, 4:11])
        r1120 = _nanmean(ratio[:, 11:21])
        add(r03 - r1120, "ds_ratio_delta")
        add(r03 - 2 * r410 + r1120, "ds_ratio_accel")
    if spec.get("missing_pattern", False):
        wins = {"w0_3": (0, 3), "w4_10": (4, 10), "w11_20": (11, 20), "w21_45": (21, 45), "all": (0, 45)}
        agg = {k: [] for k in wins}
        for var in spec["log_vars"]:
            m = _lag_matrix(df, var)
            fin = np.isfinite(m)
            for wn, (lo, hi) in wins.items():
                miss = 1.0 - fin[:, lo:hi + 1].mean(axis=1)
                agg[wn].append(miss)
                if var in ("CHL", "DIATO"):
                    add(miss, f"miss_{var}_{wn}")
        for wn in wins:
            add(np.mean(agg[wn], axis=0), f"miss_logvars_{wn}")
    if spec.get("thermal", False):
        sst = _lag_matrix(df, "SST")
        add(_slope(sst[:, :11]), "thermal_sst_slope0_10")
        add(_nanmean(sst[:, :3]) - _nanmean(sst[:, 3:11]), "thermal_sst_heat_diff")
        last = _last(sst)[0]
        doy = np.clip(pd.to_datetime(df["Date"]).dt.dayofyear.to_numpy(int), 1, 366)
        week = np.clip((doy - 1) // 7, 0, 52)
        cl = pd.to_numeric(df["spatial_cluster"], errors="coerce").to_numpy(float)
        wm = np.asarray(stats.get("sst_wmean"), float)
        ws = np.asarray(stats.get("sst_wstd"), float)
        n_c = wm.shape[0]
        cidx = np.full(len(df), n_c - 1, dtype=int)
        for c in CLUSTERS:
            cidx[cl == c] = c
        add((last - wm[cidx, week]) / ws[cidx, week], "thermal_sst_anom_cluster_week")
        fin = np.isfinite(sst)
        add(np.where(fin & (sst > stats.get("sst_p75", 0.0)), 1.0, 0.0).sum(axis=1), "thermal_sst_n_above_p75")
        add(np.where(fin & (sst > stats.get("sst_p90", 0.0)), 1.0, 0.0).sum(axis=1), "thermal_sst_n_above_p90")
    if spec.get("target_clim", False) and "target_table" in stats:
        counts_all = np.asarray(stats["target_counts"], float)
        table = np.asarray(stats["target_table"], float)
        prior = np.asarray(stats["target_prior"], float)
        alpha = float(stats.get("target_alpha", 10.0))
        cl = pd.to_numeric(df["spatial_cluster"], errors="coerce").to_numpy(float)
        month = pd.to_datetime(df["Date"]).dt.month.to_numpy(int)
        n_c = table.shape[0]
        cidx = np.full(len(df), n_c - 1, dtype=int)
        for c in CLUSTERS:
            cidx[cl == c] = c
        midx = np.clip(month - 1, 0, 11)
        p = table[cidx, midx, :].copy()
        if target_loo is not None and len(target_loo) == len(df):
            yl = np.asarray(target_loo, int)
            cnt = counts_all[cidx, midx, :].copy()
            n = cnt.sum(axis=1)
            for i in range(len(df)):
                if 0 <= yl[i] <= 3:
                    cnt[i, yl[i]] -= 1.0
                    n[i] -= 1.0
            good = n > 0
            p = (cnt + alpha * prior[None, :]) / (np.maximum(n, 0)[:, None] + alpha)
            p[~good] = prior[None, :]
        for k in range(4):
            add(p[:, k], f"target_clim_p{k}")
    if spec.get("season_interact", False):
        month = pd.to_datetime(df["Date"]).dt.month.to_numpy(float)
        warm = ((month >= 5) & (month <= 10)).astype(float)
        add(warm, "warm_season")
        for fname in ("logCHL_all", "logDIATO_all", "logHAPTO_all", "logGREEN_all", "logMICRO_all",
                      "SST_last", "UI_last", "logDIATO_w0_3", "logCHL_w0_3", "logHAPTO_w0_3"):
            if fname in base_names:
                add(warm * base_x[:, base_names.index(fname)], f"warm_x_{fname}")
    if spec.get("time_trend", False):
        year = pd.to_datetime(df["Date"]).dt.year.to_numpy(float)
        add((year - 2013.0) / 10.0, "time_year")
    if spec.get("season_harmonics", None):
        H = int(spec["season_harmonics"])
        day = pd.to_datetime(df["Date"]).dt.dayofyear.to_numpy(float)
        angle = 2 * np.pi * day / 365.0
        for k in range(3, H + 1):
            add(np.cos(k * angle), f"cos{k}")
            add(np.sin(k * angle), f"sin{k}")
    if spec.get("lowrank_k", None) and "lr_modes" in stats:
        k_req = int(spec["lowrank_k"])
        lr_vars = stats["lr_vars"]
        modes_all = np.asarray(stats["lr_modes"], float)
        means = np.asarray(stats["lr_mean"], float)
        stds = np.asarray(stats["lr_std"], float)
        colmeans = np.asarray(stats["lr_colmean"], float)
        for vi, var in enumerate(lr_vars):
            m = _lag_matrix(df, var).astype(float)
            if var in LOG_VARS:
                m = np.log(np.clip(m, 0, None) + EPS)
            ms = (m - means[vi]) / stds[vi]
            filled = np.where(np.isfinite(ms), ms, colmeans[vi][None, :])
            k = min(k_req, modes_all.shape[1])
            coefs = filled @ modes_all[vi, :k, :].T
            for j in range(k):
                add(coefs[:, j], f"lr_{var}_c{j}")
    if spec.get("self_norm", False):
        sn_x, sn_names, sn_ind = _self_norm_features(df, spec)
        for j in range(sn_x.shape[1]):
            if sn_names[j] in ("cos1", "sin1", "cos2", "sin2") or sn_names[j].startswith("cluster_"):
                continue
            add(sn_x[:, j], sn_names[j])
    lam_cp = spec.get("cluster_pool_lambda", None)
    if lam_cp is not None:
        cl = pd.to_numeric(df["spatial_cluster"], errors="coerce").to_numpy(float)
        lam = float(lam_cp)
        pool_feats = ["logCHL_all", "logDIATO_all", "logHAPTO_all", "logGREEN_all", "logMICRO_all",
                      "logDINO_all", "logDIATO_w0_3", "logCHL_w0_3", "logHAPTO_w0_3", "SST_last",
                      "UI_last", "UI_w0_3"]
        for c in CLUSTERS:
            one = (cl == c).astype(float)
            for fname in pool_feats:
                if fname in base_names:
                    add(one * base_x[:, base_names.index(fname)], f"cp_{c}_{fname}")
    if spec.get("bloom_persistence", False) and "bp_ratio_p75" in stats:
        d = np.log(np.clip(_lag_matrix(df, "DIATO"), 0, None) + EPS)
        c = np.log(np.clip(_lag_matrix(df, "CHL"), 0, None) + EPS)
        ratio = d - c
        fin = np.isfinite(ratio)
        th75 = float(stats.get("bp_ratio_p75", 0.0)); th50 = float(stats.get("bp_ratio_p50", 0.0))
        high = fin & (ratio > th75)
        add(high.mean(axis=1), "bp_ratio_frac_high75_all")
        add(high[:, :11].mean(axis=1), "bp_ratio_frac_high75_w0_10")
        # longest consecutive run of high ratio across lags 0..45
        longest = np.zeros(len(df)); cur = np.zeros(len(df))
        for j in range(46):
            cur = np.where(high[:, j], cur + 1, 0)
            longest = np.maximum(longest, cur)
        add(longest, "bp_ratio_longest_run_high75")
        add(np.where(fin & (ratio > th50), 1.0, 0.0).mean(axis=1), "bp_ratio_frac_high50_all")
        add(_nanmean(ratio), "bp_ratio_mean_all")
        add(_slope(ratio), "bp_ratio_slope_all")
        high_d = np.isfinite(d) & (d > float(stats.get("bp_diato_p75", 0.0)))
        add(high_d.mean(axis=1), "bp_diato_frac_high75_all")
        cur = np.zeros(len(df)); longest_d = np.zeros(len(df))
        for j in range(46):
            cur = np.where(high_d[:, j], cur + 1, 0)
            longest_d = np.maximum(longest_d, cur)
        add(longest_d, "bp_diato_longest_run_high75")
    if spec.get("pft_residual", False) and "pft_coefs" in stats:
        okp = stats.get("pft_pred_cols", [])
        idxp = [base_names.index(n) for n in okp if n in base_names]
        Xp = base_x[:, idxp] if idxp else np.zeros((len(df), 0))
        for var, coef in stats["pft_coefs"].items():
            tgt = f"log{var}_all"
            if tgt not in base_names:
                continue
            yv = base_x[:, base_names.index(tgt)]
            pred = Xp @ np.asarray(coef, float) + float(stats["pft_inter"][var])
            add(yv - pred, f"pftres_{var}_all")
    if spec.get("basis_lags", None) and spec["basis_lags"].get("mode") == "addon":
        bx, bn, bi = _basis_lag_block(df, spec, vars_=spec["basis_lags"].get("vars"), n_basis=spec["basis_lags"].get("n_basis", 6))
        for j in range(bx.shape[1]):
            add(bx[:, j], bn[j])
    if spec.get("thermal_bloom", False) and "tb_sst_p75" in stats:
        def col(nm):
            return base_x[:, base_names.index(nm)] if nm in base_names else np.full(len(df), np.nan)
        sst = col("SST_last"); chl = col("logCHL_all")
        sst_w7 = col("SST_w0_7"); ui = col("UI_last")
        s_hi = (sst > stats["tb_sst_p75"]).astype(float)
        s_vhi = (sst > stats["tb_sst_p90"]).astype(float)
        c_hi = (chl > stats["tb_chl_p75"]).astype(float)
        c_vhi = (chl > stats["tb_chl_p90"]).astype(float)
        add(s_hi, "tb_sst_high75"); add(s_vhi, "tb_sst_high90")
        add(c_hi, "tb_chl_high75"); add(c_vhi, "tb_chl_high90")
        add(s_hi * c_hi, "tb_sst75_x_chl75")
        add(sst * chl, "tb_sst_x_chl")
        add(sst_w7 * chl, "tb_sstw7_x_chl")
        add(np.clip(ui, -2, 2) * c_hi, "tb_ui_x_chlhigh")
    return np.column_stack(cols), names, np.array(is_ind)


def _raw_features_nofilter(df, spec, stats=None, target_loo=None):
    """Feature columns before filling (may contain NaN), as (matrix, names, indicator_mask)."""
    if spec.get("multiscale_only", False):
        return _multiscale_features(df, spec)
    if spec.get("self_norm_only", False):
        return _self_norm_features(df, spec)
    base_x, base_names, base_ind = _base_raw_features(df, spec)
    extra_keys = ("cluster_season", "slope", "persist", "avail", "anom", "upwell_relax", "phenology",
                  "diatom_succession", "missing_pattern", "thermal", "target_clim", "season_interact",
                  "time_trend", "season_harmonics", "lowrank_k", "self_norm",
                  "cluster_pool_lambda", "bloom_persistence", "pft_residual", "thermal_bloom", "basis_lags")
    if not any(spec.get(k, False) for k in extra_keys):
        return base_x, base_names, base_ind
    if stats is None:
        stats = _learn_extra_stats(df, spec, base_x, base_names)
    return _extra_features(df, spec, base_x, base_names, stats, target_loo=target_loo)


def raw_features(df, spec, stats=None, target_loo=None):
    if spec.get("raw_lags", False):
        x, names, ind = _raw_lag_replace_features(df, spec)
        tokens = spec.get("drop_tokens")
        if tokens:
            keep = np.array([not any(str(tok) in str(nm) for tok in tokens) for nm in names], dtype=bool)
            x = x[:, keep]; names = [nm for nm, kp in zip(names, keep) if kp]; ind = ind[keep]
        return x, names, ind
    if spec.get("basis_lags", None) and spec["basis_lags"].get("mode") == "replace":
        x, names, ind = _basis_replace_features(df, spec)
        tokens = spec.get("drop_tokens")
        if tokens:
            keep = np.array([not any(str(tok) in str(nm) for tok in tokens) for nm in names], dtype=bool)
            x = x[:, keep]; names = [nm for nm, kp in zip(names, keep) if kp]; ind = ind[keep]
        return x, names, ind
    x, names, ind = _raw_features_nofilter(df, spec, stats, target_loo=target_loo)
    tokens = spec.get("drop_tokens")
    if tokens:
        keep = np.array([not any(str(tok) in str(nm) for tok in tokens) for nm in names], dtype=bool)
        x = x[:, keep]; names = [nm for nm, kp in zip(names, keep) if kp]; ind = ind[keep]
    return x, names, ind

def fit_state(train, spec=DEFAULT_SPEC):
    """Everything learned from the training rows: feature medians, z-score and optional-block statistics."""
    if spec.get("raw_lags", False):
        x, names, ind = _raw_lag_replace_features(train, spec)
        stats = {}
    elif spec.get("basis_lags", None) and spec["basis_lags"].get("mode") == "replace":
        x, names, ind = _basis_replace_features(train, spec)
        stats = {}
    elif spec.get("multiscale_only", False):
        x, names, ind = _multiscale_features(train, spec)
        stats = {}
    elif spec.get("self_norm_only", False):
        x, names, ind = _self_norm_features(train, spec)
        stats = {}
    else:
        base_x, base_names, _ = _base_raw_features(train, spec)
        stats = _learn_extra_stats(train, spec, base_x, base_names)
        x, names, ind = raw_features(train, spec, stats, target_loo=None)
    clim_stats = {}
    if spec.get("clim_all", None) in ("addon", "replace"):
        cl_tr = pd.to_numeric(train["spatial_cluster"], errors="coerce").to_numpy(float)
        mo_tr = pd.to_datetime(train["Date"]).dt.month.to_numpy(int)
        n_c = len(CLUSTERS) + 1; nf = x.shape[1]
        cidx_tr = np.full(len(train), n_c - 1, dtype=int)
        for c in CLUSTERS:
            cidx_tr[cl_tr == c] = c
        g_mu = np.nanmean(x, axis=0); g_sd = np.nanstd(x, axis=0)
        g_mu = np.where(np.isfinite(g_mu), g_mu, 0.0)
        g_sd = np.where(np.isfinite(g_sd) & (g_sd > 1e-9), g_sd, 1.0)
        cm = np.tile(g_mu, (n_c, 12, 1)); cs = np.tile(g_sd, (n_c, 12, 1))
        for c in range(n_c):
            for m in range(1, 13):
                sel = (cidx_tr == c) & (mo_tr == m) if c < len(CLUSTERS) else (mo_tr == m)
                if sel.sum() >= 5:
                    mu = np.nanmean(x[sel], axis=0); sd = np.nanstd(x[sel], axis=0)
                    cm[c, m - 1] = np.where(np.isfinite(mu), mu, g_mu)
                    cs[c, m - 1] = np.where(np.isfinite(sd) & (sd > 1e-9), sd, g_sd)
        clim_stats = {"clim_all_mean": cm, "clim_all_std": cs}
        anom = (x - cm[cidx_tr, np.clip(mo_tr - 1, 0, 11)]) / cs[cidx_tr, np.clip(mo_tr - 1, 0, 11)]
        if spec.get("clim_all") == "replace":
            x = anom
        else:
            x = np.hstack([x, anom])
            names = list(names) + [f"clim_{nm}" for nm in names]
            ind = np.concatenate([ind, np.zeros(ind.shape[0], dtype=bool)])
    medians = np.nanmedian(x, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    filled = np.where(np.isfinite(x), x, medians)
    state = {"spec": spec, "names": names, "medians": medians}
    state.update(clim_stats)
    if spec.get("cluster_norm", False):
        cl = pd.to_numeric(train["spatial_cluster"], errors="coerce").to_numpy(float)
        n_c = len(CLUSTERS) + 1
        cidx = np.full(len(train), n_c - 1, dtype=int)
        for c in CLUSTERS:
            cidx[cl == c] = c
        g_mu = filled.mean(axis=0)
        g_sd = filled.std(axis=0)
        g_sd = np.where(g_sd > 1e-9, g_sd, 1.0)
        cm = np.tile(g_mu, (n_c, 1))
        cs = np.tile(g_sd, (n_c, 1))
        for c in range(len(CLUSTERS)):
            sel = cidx == c
            if sel.sum() >= 10:
                mu = filled[sel].mean(axis=0)
                sd = filled[sel].std(axis=0)
                cm[c] = np.where(np.isfinite(mu), mu, g_mu)
                cs[c] = np.where(np.isfinite(sd) & (sd > 1e-9), sd, g_sd)
        state["cl_mean"] = cm
        state["cl_std"] = cs
        filled = (filled - cm[cidx]) / cs[cidx]
    if spec.get("rank_transform", False) or spec.get("quantile_normal", False):
        n_feat = filled.shape[1]
        qgrid = np.linspace(0.0, 1.0, 65)
        knots = np.zeros((n_feat, len(qgrid)))
        for j in range(n_feat):
            col = filled[:, j]
            knots[j] = np.quantile(col, qgrid)
        state["rank_knots"] = knots
        ranked = np.zeros_like(filled)
        for j in range(n_feat):
            kj = knots[j]
            if kj[-1] - kj[0] <= 1e-12:
                ranked[:, j] = 0.5
            else:
                ranked[:, j] = np.interp(filled[:, j], kj, qgrid)
        if spec.get("quantile_normal", False):
            ranked = ndtri(np.clip(ranked, 0.001, 0.999))
        filled = ranked
        ind = np.zeros_like(ind, dtype=bool)
    mean, std = filled.mean(axis=0), filled.std(axis=0)
    std = np.where(std > 1e-12, std, 1.0)
    if not spec.get("cluster_norm", False) and not spec.get("rank_transform", False):
        mean = np.where(ind, 0.0, mean); std = np.where(ind, 1.0, std)
    if not spec.get("zscore", True):
        mean, std = np.zeros_like(mean), np.ones_like(std)
    state.update({"mean": mean, "std": std})
    state.update(stats)
    return state


def transform(df, state, fill=True, target_loo=None):
    """Data matrix X: explicit preprocessing learned on training (medians, cluster norm, rank, z-score)."""
    spec = state["spec"]
    x, _, _ = raw_features(df, spec, state, target_loo=target_loo)
    if spec.get("clim_all", None) in ("addon", "replace") and "clim_all_mean" in state:
        cl = pd.to_numeric(df["spatial_cluster"], errors="coerce").to_numpy(float)
        mo = pd.to_datetime(df["Date"]).dt.month.to_numpy(int)
        cm = np.asarray(state["clim_all_mean"], float); cs = np.asarray(state["clim_all_std"], float)
        n_c = cm.shape[0]
        cidx = np.full(len(df), n_c - 1, dtype=int)
        for c in CLUSTERS:
            cidx[cl == c] = c
        midx = np.clip(mo - 1, 0, 11)
        anom = (x - cm[cidx, midx]) / cs[cidx, midx]
        if spec.get("clim_all") == "replace":
            x = anom
        else:
            x = np.hstack([x, anom])
    if fill:
        x = np.where(np.isfinite(x), x, state["medians"])
    if spec.get("cluster_norm", False) and "cl_mean" in state:
        cl = pd.to_numeric(df["spatial_cluster"], errors="coerce").to_numpy(float)
        cm = np.asarray(state["cl_mean"], float)
        cs = np.asarray(state["cl_std"], float)
        n_c = cm.shape[0]
        cidx = np.full(len(df), n_c - 1, dtype=int)
        for c in CLUSTERS:
            cidx[cl == c] = c
        x = (x - cm[cidx]) / cs[cidx]
    if (spec.get("rank_transform", False) or spec.get("quantile_normal", False)) and "rank_knots" in state:
        knots = np.asarray(state["rank_knots"], float)
        qgrid = np.linspace(0.0, 1.0, knots.shape[1])
        ranked = np.zeros_like(x)
        for j in range(x.shape[1]):
            kj = knots[j]
            if kj[-1] - kj[0] <= 1e-12:
                ranked[:, j] = 0.5
            else:
                ranked[:, j] = np.interp(x[:, j], kj, qgrid)
        if spec.get("quantile_normal", False):
            ranked = ndtri(np.clip(ranked, 0.001, 0.999))
        x = ranked
    x = (x - state["mean"]) / state["std"]
    for key in ("adv_scale", "sig_scale", "stab_scale"):
        sc = state.get(key)
        if sc is not None:
            x = x * np.asarray(sc, float)[None, :]
    lam_cp = spec.get("cluster_pool_lambda", None)
    if lam_cp is not None and "names" in state:
        cp_idx = np.array([str(n).startswith("cp_") for n in state["names"]], bool)
        if cp_idx.any():
            x[:, cp_idx] = x[:, cp_idx] * float(lam_cp)
    clip_v = spec.get("clip_value")
    if clip_v:
        x = np.clip(x, -float(clip_v), float(clip_v))
    return x


def decide(proba, log_offset):
    """Class decision: argmax of log p(c|x) + offset_c (offsets chosen on validation to maximise macro recall)."""
    return np.argmax(np.log(np.clip(proba, 1e-12, 1.0)) + np.asarray(log_offset)[None, :], axis=1)


def _logit(p):
    p = np.clip(p, 1e-9, 1.0 - 1e-9)
    return np.log(p / (1.0 - p))


def r3_block(df, medians):
    """Day-0 inputs of the class-3 classifier R: season harmonics, SST, UI, log CHL, CHL uncertainty."""
    angle = 2.0 * np.pi * pd.to_datetime(df["Date"]).dt.dayofyear.to_numpy(float) / 365.0
    cols = [np.cos(angle), np.sin(angle), np.cos(2.0 * angle), np.sin(2.0 * angle)]
    for name in ("SST", "UI", "CHL", "CHL_uncertainty"):
        col = f"{name}_lag0"
        v = (pd.to_numeric(df[col], errors="coerce").to_numpy(float) if col in df.columns
             else np.full(len(df), np.nan))
        v = np.where(np.isfinite(v), v, medians[name])
        cols.append(np.log(np.maximum(v, 1e-6)) if name == "CHL" else v)
    return np.column_stack(cols)


def r3_transform(df, r3):
    """Z-score with the stored training mean/std and append the one-hot of spatial_cluster."""
    z = (r3_block(df, r3["medians"]) - r3["mean"]) / r3["std"]
    cl = pd.to_numeric(df["spatial_cluster"], errors="coerce").to_numpy(float)
    return np.hstack([z, (cl[:, None] == np.asarray(r3["clusters"], float)[None, :]).astype(float)])


def r3_proba(r3, df):
    """P(class 3) of R, moved from its balanced 1/2 prior to the 1/4 prior used by Q1."""
    dec = r3["estimator"].decision_function(r3_transform(df, r3))
    gamma = float(r3.get("gamma", 1.0))
    return 1.0 / (1.0 + np.exp(-(dec - gamma * np.log(3.0))))


def mix_class3(p, p3_r):
    """Average P(3) of Q1 and R in logit space; classes 0/1/2 keep their Q1 proportions."""
    p3 = 1.0 / (1.0 + np.exp(-(0.5 * _logit(p[:, 3]) + 0.5 * _logit(p3_r))))
    out = np.empty_like(p, dtype=float)
    out[:, :3] = p[:, :3] * ((1.0 - p3) / np.clip(1.0 - p[:, 3], 1e-9, 1.0))[:, None]
    out[:, 3] = p3
    return out / out.sum(axis=1, keepdims=True)


def predict_proba(model, df):
    """Average class probabilities of the stored estimator(s) (columns = classes 0..3)."""
    kind = model.get("kind", "proba")
    if kind == "ensemble":
        total = np.zeros((len(df), 4))
        for member, weight in zip(model["members"], model["weights"]):
            total += weight * predict_proba(member, df)
        return total / max(sum(model["weights"]), 1e-12)
    if kind == "q1_mix":
        p_l1 = predict_proba(model["l1"], df)
        n1 = model["n1"]
        x = transform(df, n1["state"], fill=True)
        score = x @ np.asarray(n1["coef"], float) + float(n1["intercept"])
        mu = np.asarray(n1["mu"], float)
        sigma = max(float(n1["sigma"]), 1e-8)
        logd = -0.5 * ((score[:, None] - mu[None, :]) / sigma) ** 2
        logd -= logd.max(axis=1, keepdims=True)
        p_n1 = np.exp(logd)
        p_n1 /= p_n1.sum(axis=1, keepdims=True)
        p_q1 = 0.5 * p_l1 + 0.5 * p_n1
        if model.get("r3") is None:
            return p_q1
        return mix_class3(p_q1, r3_proba(model["r3"], df))
    state = model["state"]
    x = transform(df, state, fill=model["fill"])
    probs = []
    for est in model["estimators"]:
        p = np.zeros((len(df), 4))
        p[:, est.classes_.astype(int)] = est.predict_proba(x)
        probs.append(p)
    return np.mean(probs, axis=0)


def predict_class(model, df):
    """Final class decision: argmax of log-probabilities plus any stored log offsets."""
    proba = predict_proba(model, df)
    offset = np.asarray(model.get("log_offset", np.zeros(4)), dtype=float)
    return decide(proba, offset)

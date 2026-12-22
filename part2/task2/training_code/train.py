"""Task 2 final model: Q1 + R.

Q1 = 0.5 * L1 (bagged L2 logistic regression) + 0.5 * N1 (ordinal Ridge direction
ignoring class 1, turned into class probabilities by Gaussian densities on OOF scores).
R = logistic regression "class 3 vs rest" on day-0 inputs; its P(3) is averaged with
Q1's in logit space. Class = argmax of the resulting probabilities.

Hyperparameters were selected by nested CV (ronda II3); this script reproduces
best_model/model.pkl from data/classification_task2_train.csv deterministically.
All preprocessing is explicit (median fill + z-score + adversarial feature attenuation).
"""

import copy
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
PART2 = HERE.parent.parent
for _cand in (HERE.parent.parent, HERE.parent.parent.parent, HERE.parent.parent.parent.parent):
    if (_cand / "data" / "classification_task2_train.csv").exists():
        PART2 = _cand
        break
    if (_cand / "part2" / "data" / "classification_task2_train.csv").exists():
        PART2 = _cand / "part2"
        break
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "best_model"))
import common, utils  # noqa: E402

DATA_PATH = PART2 / "data" / "classification_task2_train.csv"
MODEL_PATH = HERE.parent / "best_model" / "model.pkl"
TARGET = "PN"

# Artificial masking is off in the final recipe (chosen by nested CV); K identical copies
# are still averaged as a deterministic bag.
AUG = {"cell": 0.0, "block": 0.0, "sat_only": False}
SPEC = {**utils.DEFAULT_SPEC, "ratios": False, "unc": False}
H67 = {
    "algo": "logreg",
    "params": {"C": 0.002},
    "drop_years": [2014, 2015, 2017],
    "w2020": 1.0,
    "balanced": True,
    "decision": "none",
    "spec": dict(SPEC),
    "adv_filter": {"mode": "attenuate", "strength": 3.5, "C": 2.0, "labels": "all"},
    "ordinal_smooth": 0.05,
}


def bag_cand(base, offset=0, K=10):
    """Candidate wrapping K copies of a model with consecutive member seeds."""
    return {
        "algo": "ensemble",
        "members": [copy.deepcopy(base) for _ in range(K)],
        "tune_weights": False,
        "weights": [1.0] * K,
        "decision": "none",
        "drop_years": [],
        "member_seeds": True,
        "seed_offset": offset,
        "K": K,
    }


def prep(tr):
    """Build Q1 training matrices, ordinal targets and balanced 3-class weights."""
    kept = common.keep_rows(tr, H67)
    state = utils.fit_state(kept, dict(SPEC))
    state["fill_default"] = True
    x0 = utils.transform(kept, state, fill=True)
    x0 = common._apply_adv_filter(state, x0, kept, H67)
    y = kept[TARGET].to_numpy().astype(int)
    ymap = np.array([{0: 0, 2: 1, 3: 2}.get(int(v), -1) for v in y])
    counts = {c: (y == c).sum() for c in (0, 2, 3)}
    n3 = sum(counts.values())
    w3 = np.zeros(len(y))
    for c in (0, 2, 3):
        w3[y == c] = n3 / max(counts[c], 1) / 3.0
    w3 *= np.where(kept.Year.to_numpy() == 2020, H67["w2020"], 1.0)
    return kept, state, x0, y, ymap, w3


def fit_n1_direction(kept, state, x0, y, ymap, w3, K=10, alpha=100.0):
    """Average K Ridge regressions on the ordinal direction (classes 0, 2, 3)."""
    coefs, ints = [], []
    for s in range(K):
        masked = common.mask_df(kept, cell=AUG["cell"], block=AUG["block"],
                                sat_only=False, seed=s + 17)
        xm = utils.transform(masked, state, fill=True)
        X = np.vstack([x0, xm])
        Y = np.concatenate([ymap, ymap])
        W = np.concatenate([w3, w3])
        m = Y >= 0
        reg = Ridge(alpha=alpha).fit(X[m], Y[m], sample_weight=W[m])
        coefs.append(reg.coef_)
        ints.append(float(reg.intercept_))
    return np.mean(coefs, axis=0), float(np.mean(ints))


def fit_gaussian_oof(kept, state, x0, y, ymap, w3, K=10, alpha=100.0):
    """Per-class Gaussian parameters of N1 scores from inner out-of-fold predictions."""
    counts = np.bincount(y, minlength=4)
    nsp = int(min(4, max(2, counts[counts > 0].min())))
    skf = StratifiedKFold(n_splits=nsp, shuffle=True, random_state=0)
    scores_oof = np.zeros(len(kept))
    for itr, iva in skf.split(x0, y):
        inner = kept.iloc[itr].reset_index(drop=True)
        sc = np.zeros(len(iva))
        for s in range(K):
            masked = common.mask_df(inner, cell=AUG["cell"], block=AUG["block"],
                                    sat_only=False, seed=s + 17)
            xm = utils.transform(masked, state, fill=True)
            X = np.vstack([x0[itr], xm])
            Y = np.concatenate([ymap[itr], ymap[itr]])
            W = np.concatenate([w3[itr], w3[itr]])
            m = Y >= 0
            reg = Ridge(alpha=alpha).fit(X[m], Y[m], sample_weight=W[m])
            sc += reg.predict(x0[iva]) / K
        scores_oof[iva] = sc
    mu = np.zeros(4)
    var_sum = 0.0
    ns = 0
    for c in range(4):
        v = scores_oof[y == c]
        mu[c] = v.mean() if len(v) else scores_oof.mean()
        var_sum += ((v - mu[c]) ** 2).sum() if len(v) else 0.0
        ns += len(v)
    sigma = float(np.sqrt(max(var_sum / max(ns, 1), 1e-8)))
    return mu, sigma


def fit_r3(df):
    """Class 3 vs rest: balanced L2 logistic regression (C=5) on rows with CHL measured on day 0.

    Trained on all years; P(3) is shifted by -0.5*log(3) before mixing (gamma stored in r3).
    """
    t = df[df["CHL_lag0"].notna()].reset_index(drop=True)
    medians = {v: float(t[f"{v}_lag0"].median())
               for v in ("SST", "UI", "CHL", "CHL_uncertainty")}
    block = utils.r3_block(t, medians)
    r3 = {"medians": medians, "mean": block.mean(axis=0), "std": block.std(axis=0),
          "clusters": sorted(int(c) for c in t["spatial_cluster"].unique())}
    r3["gamma"] = 0.5
    r3["estimator"] = LogisticRegression(C=5.0, solver="liblinear", class_weight="balanced").fit(
        utils.r3_transform(t, r3), (t[TARGET].to_numpy(int) == 3).astype(int))
    return r3


def main():
    df = common.read_data(DATA_PATH)
    l1_model = common.fit(df, bag_cand(copy.deepcopy(H67), 0, 10), seed=0)
    kept, state, x0, y, ymap, w3 = prep(df)
    coef, intercept = fit_n1_direction(kept, state, x0, y, ymap, w3, K=10)
    mu, sigma = fit_gaussian_oof(kept, state, x0, y, ymap, w3, K=10)
    model = {
        "kind": "q1_mix",
        "l1": l1_model,
        "n1": {"state": state, "coef": np.asarray(coef, float), "intercept": float(intercept),
               "mu": np.asarray(mu, float), "sigma": float(sigma)},
        "r3": fit_r3(df),
        "log_offset": np.zeros(4),
        "decision": "none",
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as handle:
        pickle.dump(model, handle)
    print("Saved", MODEL_PATH)
    print("L1 members:", len(l1_model["members"]), "features:", len(state["names"]),
          "N1 mu:", np.round(mu, 4).tolist(), "sigma:", round(sigma, 4))


if __name__ == "__main__":
    main()

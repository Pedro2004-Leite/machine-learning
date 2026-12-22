"""Training and model selection for Task 2 (Pseudo-nitzschia multiclass {0, 1, 2, 3})."""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "best_model"))
import utils_colega as utils  # noqa: E402


def locate_dataset() -> Path:
    filename = "classification_task2_train.xlsx"
    search_roots = [Path.cwd(), HERE, *HERE.parents[:4]]
    for base in search_roots:
        for candidate in (base / filename, base / "data" / filename):
            if candidate.exists():
                return candidate
    raise FileNotFoundError(f"Could not locate '{filename}'.")


def read_data(path: str | Path) -> pd.DataFrame:
    df = pd.read_excel(path, engine="openpyxl") if str(path).endswith(".xlsx") else pd.read_csv(path)
    df.columns = [str(c).strip().replace(" ", "_") for c in df.columns]
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values(by=["Date", "spatial_cluster"]).reset_index(drop=True)


def evaluate_oof(df: pd.DataFrame, fit_fn, n_splits: int = 5) -> tuple[float, float, np.ndarray]:
    """Compute raw OOF BAcc and prior-tuned OOF BAcc via nested out-of-fold probabilities."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    y_all = df["PN"].to_numpy(dtype=np.int64)
    oof_probs = np.zeros((len(df), 4), dtype=np.float64)

    for tr_idx, va_idx in skf.split(df, y_all):
        model = fit_fn(df.iloc[tr_idx].copy())
        oof_probs[va_idx] = utils.predict_proba_classes(model, df.iloc[va_idx].copy())

    raw_bacc = float(balanced_accuracy_score(y_all, np.argmax(oof_probs, axis=1)))
    mult = utils.tune_class_multipliers(y_all, oof_probs)
    tuned_bacc = float(balanced_accuracy_score(y_all, np.argmax(oof_probs * mult, axis=1)))
    return raw_bacc, tuned_bacc, mult


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else locate_dataset()
    df = read_data(path)

    candidates = []

    for c_val in [0.01, 0.05, 0.1, 0.5]:
        name = f"Ordinal Logistic Regression (C={c_val:g})"
        fn = lambda tr, c=c_val: utils.fit_ordinal_logreg(tr, utils.DEFAULT_SPEC, C=c)
        raw_b, tuned_b, mult = evaluate_oof(df, fn)
        candidates.append((name, raw_b, tuned_b, mult, fn))

    for leaves, lr in [(15, 0.03), (15, 0.05), (31, 0.03)]:
        name = f"Ordinal HistGradientBoosting (leaves={leaves}, lr={lr})"
        fn = lambda tr, ml=leaves, l=lr: utils.fit_ordinal_hgb(tr, utils.DEFAULT_SPEC, max_leaf_nodes=ml, learning_rate=l)
        raw_b, tuned_b, mult = evaluate_oof(df, fn)
        candidates.append((name, raw_b, tuned_b, mult, fn))

    for leaf, mf in [(3, 0.3), (5, 0.3), (3, "sqrt")]:
        name = f"Extra Trees (leaf={leaf}, feat={mf})"
        fn = lambda tr, l=leaf, f=mf: utils.fit_extra_trees_multiclass(tr, utils.DEFAULT_SPEC, min_samples_leaf=l, max_features=f)
        raw_b, tuned_b, mult = evaluate_oof(df, fn)
        candidates.append((name, raw_b, tuned_b, mult, fn))

    print("=" * 88)
    print("Task 2 Model Comparison (5-Fold Stratified Out-of-Fold Balanced Accuracy)")
    print("=" * 88)
    for name, raw_b, tuned_b, _, _ in sorted(candidates, key=lambda x: x[2], reverse=True):
        print(f" -> {name:<54} | Raw BAcc: {raw_b:.4f} | Tuned BAcc: {tuned_b:.4f}")

    best_name, best_raw, best_tuned, best_mult, best_fn = max(candidates, key=lambda x: x[2])

    tr_2019 = df[df["Year"] < 2020].copy()
    va_2020 = df[df["Year"] == 2020].copy()
    oot_model = best_fn(tr_2019)
    oot_model["class_multipliers"] = best_mult
    oot_preds = utils.predict_classes(oot_model, va_2020)
    oot_bacc = balanced_accuracy_score(va_2020["PN"].to_numpy(dtype=np.int64), oot_preds)

    print("\n" + "=" * 88)
    print(f"Selected Winner: {best_name}")
    print(f" -> 5-Fold OOF Raw BAcc   : {best_raw:.4f}")
    print(f" -> 5-Fold OOF Tuned BAcc : {best_tuned:.4f} (multipliers: {np.round(best_mult, 2)})")
    print(f" -> Out-of-Time 2020 BAcc : {oot_bacc:.4f}")
    print("=" * 88)
    print(classification_report(va_2020["PN"].to_numpy(dtype=np.int64), oot_preds, zero_division=0))

    final_model = best_fn(df)
    final_model["class_multipliers"] = best_mult

    out_path = HERE.parent / "best_model" / "model.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(final_model, f)
    print(f"Saved optimized Task 2 model to: {out_path}")


if __name__ == "__main__":
    main()

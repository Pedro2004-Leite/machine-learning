"""Training and model selection for Task 2 (Pseudo-nitzschia multiclass {0, 1, 2, 3}).

Usage:
    python training_code/train.py data/classification_task2_train.xlsx
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "best_model"))
import utils  # noqa: E402

C_GRID = [0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0]
ET_GRID = [
    {"n_estimators": 400, "min_samples_leaf": 2, "max_features": "sqrt", "class_weight": "balanced"},
    {"n_estimators": 400, "min_samples_leaf": 3, "max_features": "sqrt", "class_weight": "balanced_subsample"},
    {"n_estimators": 400, "min_samples_leaf": 5, "max_features": "sqrt", "class_weight": "balanced_subsample"},
    {"n_estimators": 400, "min_samples_leaf": 3, "max_features": 0.3, "class_weight": "balanced_subsample"},
]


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


def evaluate_stratified_cv(df: pd.DataFrame, fit_fn, n_splits: int = 5) -> float:
    """Stratified K-Fold CV ensuring rare Class 1 samples are balanced across folds."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    y_all = df["PN"].to_numpy(dtype=np.int64)
    oof_preds = np.zeros(len(df), dtype=np.int64)

    for tr_idx, va_idx in skf.split(df, y_all):
        tr_df = df.iloc[tr_idx].copy()
        va_df = df.iloc[va_idx].copy()
        model = fit_fn(tr_df)
        oof_preds[va_idx] = utils.predict_classes(model, va_df)

    return float(balanced_accuracy_score(y_all, oof_preds))


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else locate_dataset()
    df = read_data(path)

    print("=" * 80)
    print(f"Task 2 Model Selection | Total rows: {len(df)} | Target classes: {sorted(df['PN'].unique())}")
    print("=" * 80)

    candidates = []

    # 1. Multinomial Logistic Regression candidates
    for c_val in C_GRID:
        name = f"Logistic Regression (C={c_val:g})"
        fit_fn = lambda tr, c=c_val: utils.fit_logreg_multiclass(tr, utils.DEFAULT_SPEC, C=c)
        cv_bacc = evaluate_stratified_cv(df, fit_fn, n_splits=5)
        candidates.append(("Logistic Regression", name, cv_bacc, fit_fn))

    # 2. Extra Trees candidates
    for params in ET_GRID:
        name = (
            f"Extra Trees (leaf={params['min_samples_leaf']}, "
            f"feat={params['max_features']}, cw={params['class_weight']})"
        )
        fit_fn = lambda tr, p=params: utils.fit_extra_trees_multiclass(tr, utils.DEFAULT_SPEC, **p)
        cv_bacc = evaluate_stratified_cv(df, fit_fn, n_splits=5)
        candidates.append(("Extra Trees", name, cv_bacc, fit_fn))

    print("\n[5-Fold Stratified Out-of-Fold Balanced Accuracy (2013-2020)]")
    for _, name, score, _ in sorted(candidates, key=lambda x: x[2], reverse=True):
        print(f" -> {name:<65} | BAcc: {score:.4f}")

    # Pick best overall candidate
    best_family, best_name, best_cv_bacc, best_fit_fn = max(candidates, key=lambda x: x[2])

    # Out-of-time sanity check on 2020 (trained on 2013-2019)
    tr_2019 = df[df["Year"] < 2020].copy()
    va_2020 = df[df["Year"] == 2020].copy()
    oot_model = best_fit_fn(tr_2019)
    oot_preds = utils.predict_classes(oot_model, va_2020)
    oot_bacc = balanced_accuracy_score(va_2020["PN"].to_numpy(dtype=np.int64), oot_preds)

    print("\n" + "=" * 80)
    print(f"Selected Winner: {best_name}")
    print(f" -> 5-Fold Stratified OOF BAcc : {best_cv_bacc:.4f}")
    print(f" -> Out-of-Time 2020 BAcc      : {oot_bacc:.4f}")
    print("=" * 80)
    print("\nOut-of-Time (2020) Per-Class Recall Report:")
    print(classification_report(va_2020["PN"].to_numpy(dtype=np.int64), oot_preds, zero_division=0))

    # Fit final winning model on all 2013-2020 data and serialize
    final_model = best_fit_fn(df)
    out_path = HERE.parent / "best_model" / "model.pkl"
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(final_model, f)

    print(f"Saved final Task 2 model cleanly to: {out_path}")


if __name__ == "__main__":
    main()

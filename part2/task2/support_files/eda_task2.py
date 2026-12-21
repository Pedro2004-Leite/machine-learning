"""Generate publication-quality EDA, feature engineering, and model evaluation figures for Task 2.

Outputs 12 high-resolution PNG figures into task2/figures_task2/ ready for Overleaf.
"""

import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "best_model"))
import utils  # noqa: E402

plt.rcParams.update({
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

CLASS_COLORS = ["#2b5c8f", "#f2a900", "#e06d1b", "#b81d13"]
CLASS_LABELS = ["PN=0 (Negligible)", "PN=1 (Low)", "PN=2 (Medium)", "PN=3 (Bloom)"]


def locate_dataset() -> Path:
    filename = "classification_task2_train.xlsx"
    for base in [Path.cwd(), HERE, *HERE.parents[:4]]:
        for candidate in (base / filename, base / "data" / filename):
            if candidate.exists():
                return candidate
    raise FileNotFoundError(f"Could not locate '{filename}'.")


def save_fig(fig: plt.Figure, out_dir: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(out_dir / name, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {name}")


def plot_temporal_and_spatial_eda(df: pd.DataFrame, out_dir: Path) -> None:
    # 01. PN distribution by Year
    ct_year = pd.crosstab(df["Year"], df["PN"]).reindex(columns=[0, 1, 2, 3], fill_value=0)
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    bottom = np.zeros(len(ct_year))
    years = ct_year.index.astype(str)
    for c in range(4):
        vals = ct_year[c].to_numpy()
        ax.bar(years, vals, bottom=bottom, color=CLASS_COLORS[c], label=CLASS_LABELS[c], width=0.62)
        bottom += vals

    totals = ct_year.sum(axis=1).to_numpy()
    c1_counts = ct_year[1].to_numpy()
    for idx, (tot, c1) in enumerate(zip(totals, c1_counts)):
        pct_pos = 100.0 * (tot - ct_year[0].iloc[idx]) / max(1, tot)
        ax.text(idx, tot + 3, f"{pct_pos:.0f}%\n(C1={c1})", ha="center", va="bottom", fontsize=8)

    ax.set_ylim(0, totals.max() * 1.18)
    ax.set_title("Annual Sample Counts and Class 1 Anomaly (35/41 in 2020)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Observations")
    ax.legend(frameon=False, loc="upper left", ncol=2)
    save_fig(fig, out_dir, "01_pn_por_ano.png")

    # 02. PN distribution by Month
    ct_month = pd.crosstab(df["Month"], df["PN"]).reindex(index=range(1, 13), columns=[0, 1, 2, 3], fill_value=0)
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    bottom = np.zeros(12)
    months = [f"M{m:02d}" for m in range(1, 13)]
    for c in range(4):
        vals = ct_month[c].to_numpy()
        ax.bar(months, vals, bottom=bottom, color=CLASS_COLORS[c], label=CLASS_LABELS[c], width=0.65)
        bottom += vals

    m_tot = ct_month.sum(axis=1).to_numpy()
    high_pct = 100.0 * (ct_month[2] + ct_month[3]).to_numpy() / np.maximum(1, m_tot)
    for idx, (tot, hp) in enumerate(zip(m_tot, high_pct)):
        ax.text(idx, tot + 2, f"{hp:.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_ylim(0, m_tot.max() * 1.15)
    ax.set_title("Monthly Seasonality of Pseudo-nitzschia (% Medium/Bloom on Top)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Observations")
    ax.legend(frameon=False, loc="upper left", ncol=2)
    save_fig(fig, out_dir, "02_pn_por_mes.png")

    # 03. PN distribution by Spatial Cluster
    ct_cl = pd.crosstab(df["spatial_cluster"], df["PN"]).reindex(columns=[0, 1, 2, 3], fill_value=0)
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    bottom = np.zeros(len(ct_cl))
    cl_labels = [f"Cluster {c}" for c in ct_cl.index]
    for c in range(4):
        vals = ct_cl[c].to_numpy()
        ax.bar(cl_labels, vals, bottom=bottom, color=CLASS_COLORS[c], label=CLASS_LABELS[c], width=0.58)
        bottom += vals

    cl_tot = ct_cl.sum(axis=1).to_numpy()
    for idx, tot in enumerate(cl_tot):
        bloom_pct = 100.0 * ct_cl[3].iloc[idx] / max(1, tot)
        ax.text(idx, tot + 8, f"N={tot}\n(PN3: {bloom_pct:.0f}%)", ha="center", va="bottom", fontsize=8)

    ax.set_ylim(0, cl_tot.max() * 1.18)
    ax.set_title("Spatial Heterogeneity Across Coastal Clusters (C0–C5)")
    ax.set_xlabel("Spatial Cluster")
    ax.set_ylabel("Observations")
    ax.legend(frameon=False, loc="upper right")
    save_fig(fig, out_dir, "03_pn_por_cluster.png")


def plot_missingness_analysis(df: pd.DataFrame, out_dir: Path) -> None:
    pattern = re.compile(r"^(.+)_lag(\d+)$")
    fam_cols: dict[str, list[str]] = {}
    for col in df.columns:
        m = pattern.match(col)
        if m:
            fam_cols.setdefault(m.group(1), []).append(col)

    rows = []
    for fam, cols in sorted(fam_cols.items()):
        lag0 = f"{fam}_lag0"
        m0 = float(df[lag0].isna().mean() * 100.0) if lag0 in df.columns else np.nan
        mall = float(df[cols].isna().mean().mean() * 100.0)
        rows.append({"family": fam, "lag0_miss": m0, "all_lags_miss": mall})
    mdf = pd.DataFrame(rows).sort_values("lag0_miss", ascending=True)

    # 04. Missingness tiers across all 22 families
    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    y_pos = np.arange(len(mdf))
    ax.barh(y_pos - 0.18, mdf["lag0_miss"], height=0.35, color="#1f4e78", label="Current Day (lag0)")
    ax.barh(y_pos + 0.18, mdf["all_lags_miss"], height=0.35, color="#7fa6c9", label="Mean Across Lags 0–45")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(mdf["family"], fontsize=8.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Missing Observations (%)")
    ax.set_title("Three Missingness Tiers Across 22 Variable Families (1012 Lag Features)")
    ax.legend(frameon=False, loc="lower right")
    save_fig(fig, out_dir, "04_missing_por_familia.png")

    # 05. Missingness by Year and PN Class
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    key_cols = ["CHL_lag0", "DIATO_lag0"]
    yr_miss = df.groupby("Year")[key_cols].apply(lambda g: g.isna().mean() * 100.0)
    yr_miss.plot(kind="bar", ax=axes[0], color=["#2b5c8f", "#e06d1b"], width=0.7)
    axes[0].set_title("Satellite Missingness by Year")
    axes[0].set_ylabel("Missing (%)")
    axes[0].set_ylim(0, 105)
    axes[0].legend(["CHL (lag0)", "Phytoplankton (lag0)"], frameon=False)
    axes[0].tick_params(axis="x", rotation=0)

    pn_miss = df.groupby("PN")[key_cols].apply(lambda g: g.isna().mean() * 100.0)
    pn_miss.plot(kind="bar", ax=axes[1], color=["#2b5c8f", "#e06d1b"], width=0.65)
    axes[1].set_title("Satellite Missingness by PN Class")
    axes[1].set_ylabel("Missing (%)")
    axes[1].set_ylim(0, 105)
    axes[1].set_xticklabels(["PN=0", "PN=1", "PN=2", "PN=3"], rotation=0)
    axes[1].legend(["CHL (lag0)", "Phytoplankton (lag0)"], frameon=False)
    save_fig(fig, out_dir, "05_missing_por_ano_e_classe.png")


def plot_distributions_and_seasonality(df: pd.DataFrame, out_dir: Path) -> None:
    # 06. Raw vs Log1p boxplots by PN class
    fig, axes = plt.subplots(2, 3, figsize=(11.0, 6.5))
    specs = [
        ("SST_lag0", "SST (°C) - Raw", False),
        ("UI_lag0", "Upwelling Index - Raw", False),
        ("CHL_lag0", "CHL (mg/m³) - Raw", False),
        ("CHL_lag0", "log1p(CHL) - Compressed", True),
        ("DIATO_lag0", "log1p(DIATO) - Compressed", True),
        ("MICRO_lag0", "log1p(MICRO) - Compressed", True),
    ]
    for ax, (col, title, use_log) in zip(axes.flat, specs):
        data_groups = []
        for c in range(4):
            vals = pd.to_numeric(df.loc[df["PN"] == c, col], errors="coerce").dropna().to_numpy()
            if use_log:
                vals = np.log1p(np.maximum(0.0, vals))
            data_groups.append(vals)
        bp = ax.boxplot(data_groups, patch_artist=True, tick_labels=["PN0", "PN1", "PN2", "PN3"], showfliers=True)
        for patch, color in zip(bp["boxes"], CLASS_COLORS):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        ax.set_title(title, fontsize=10)
    fig.suptitle("Feature Distributions Across PN Severity Classes (Raw vs. log1p Scale)", fontweight="bold", y=1.01)
    save_fig(fig, out_dir, "06_distribuicoes_raw_vs_log.png")

    # 07. Polar seasonality circle (cos1, sin1)
    day = pd.to_datetime(df["Date"]).dt.dayofyear.to_numpy()
    angle = 2.0 * np.pi * day / 365.0
    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    circle = plt.Circle((0, 0), 1.0, color="#cccccc", fill=False, linestyle="--", linewidth=1.2)
    ax.add_artist(circle)

    radii = [0.78, 0.86, 0.94, 1.03]
    for c in range(4):
        mask = (df["PN"] == c).to_numpy()
        ax.scatter(
            radii[c] * np.cos(angle[mask]),
            radii[c] * np.sin(angle[mask]),
            c=CLASS_COLORS[c],
            label=CLASS_LABELS[c],
            alpha=0.65 if c == 0 else 0.85,
            s=18 if c == 0 else 36,
        )

    month_angles = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    for ang, m_name in zip(month_angles, month_names):
        ax.text(1.16 * np.cos(ang), 1.16 * np.sin(ang), m_name, ha="center", va="center", fontsize=9, fontweight="bold")

    ax.set_xlim(-1.32, 1.32)
    ax.set_ylim(-1.32, 1.32)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Seasonal Projection on Unit Circle (Fourier Harmonics Justification)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=2)
    save_fig(fig, out_dir, "07_sazonalidade_polar.png")

def plot_lag_and_collinearity_heatmaps(df: pd.DataFrame, out_dir: Path) -> None:
    # 08. Spearman correlation heatmap across Families x Lags (0..45)
    core_fams = ["DIATO", "MICRO", "DINO", "PICO", "GREEN", "PROKAR", "HAPTO", "NANO", "CHL", "SST", "UI"]
    corr_mat = np.full((len(core_fams), 46), np.nan)
    target = df["PN"]
    for i, fam in enumerate(core_fams):
        for lag in range(46):
            col = f"{fam}_lag{lag}"
            if col in df.columns:
                valid = df[col].notna()
                if valid.sum() >= 25:
                    corr_mat[i, lag] = df.loc[valid, col].corr(target.loc[valid], method="spearman")

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    im = ax.imshow(corr_mat, aspect="auto", cmap="RdBu_r", vmin=-0.35, vmax=0.35)
    ax.set_yticks(np.arange(len(core_fams)))
    ax.set_yticklabels(core_fams)
    ax.set_xticks(np.arange(0, 46, 5))
    ax.set_xticklabels([f"lag{k}" for k in range(0, 46, 5)])
    for boundary in [0.5, 7.5, 21.5]:
        ax.axvline(boundary, color="black", linestyle="--", linewidth=1.2)
    ax.set_title("Spearman Correlation with PN Across Lags 0–45 (Dashed: Aggregation Windows)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Spearman r")
    save_fig(fig, out_dir, "08_correlacao_lags_heatmap.png")

    # 09. Collinearity among 9 phytoplankton functional types at lag0
    phyto_cols = [f"{f}_lag0" for f in ["DIATO", "DINO", "HAPTO", "GREEN", "MICRO", "NANO", "PICO", "PROCHLO", "PROKAR"]]
    phyto_corr = df[phyto_cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    im = ax.imshow(phyto_corr.to_numpy(), cmap="coolwarm", vmin=-1.0, vmax=1.0)
    labels = [c.replace("_lag0", "") for c in phyto_cols]
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    for r in range(len(labels)):
        for c in range(len(labels)):
            val = phyto_corr.iloc[r, c]
            ax.text(c, r, f"{val:.2f}", ha="center", va="center", fontsize=7.5, color="black")
    ax.set_title("Phytoplankton Functional Type Collinearity (Spearman r at lag0)")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    save_fig(fig, out_dir, "09_colinearidade_fitoplancton.png")


def plot_validation_and_model_results(df: pd.DataFrame, out_dir: Path) -> None:
    # 10. Validation Scheme Diagram
    fig, ax = plt.subplots(figsize=(9.5, 3.4))
    folds = ["Fold 1", "Fold 2", "Fold 3", "Fold 4", "Fold 5", "Out-of-Time Sanity"]
    for idx, f_name in enumerate(folds):
        if idx < 5:
            for seg in range(5):
                color = "#e06d1b" if seg == idx else "#2b5c8f"
                label = "Validation Fold (20% Stratified)" if (idx == 0 and seg == 0) else (
                    "Training Folds (80% Stratified)" if (idx == 0 and seg == 1) else None
                )
                ax.barh(f_name, 0.2, left=seg * 0.2, color=color, edgecolor="white", height=0.55, label=label)
        else:
            ax.barh(f_name, 0.85, left=0.0, color="#4a7c59", edgecolor="white", height=0.55, label="Train: 2013–2019")
            ax.barh(f_name, 0.15, left=0.85, color="#b81d13", edgecolor="white", height=0.55, label="Holdout Test: 2020")

    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_xticks([])
    ax.set_title("Task 2 Validation Design: 5-Fold Stratified CV (Preserving Class 1) + 2020 Holdout")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=2)
    save_fig(fig, out_dir, "10_esquema_validacao.png")

    # 11. Evaluate representative models across all 3 families
    y_all = df["PN"].to_numpy(dtype=np.int64)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    model_specs = [
        ("Ordinal LogReg\n(C=0.05)", lambda tr: utils.fit_ordinal_logreg(tr, utils.DEFAULT_SPEC, C=0.05)),
        ("Ordinal HistGB\n(leaves=15, lr=0.03)", lambda tr: utils.fit_ordinal_hgb(tr, utils.DEFAULT_SPEC, max_leaf_nodes=15, learning_rate=0.03)),
        ("Extra Trees\n(leaf=3, feat=0.3)", lambda tr: utils.fit_extra_trees_multiclass(tr, utils.DEFAULT_SPEC, min_samples_leaf=3, max_features=0.3)),
    ]

    results = []
    oof_store = {}
    for label, fn in model_specs:
        oof_probs = np.zeros((len(df), 4), dtype=np.float64)
        for tr_idx, va_idx in skf.split(df, y_all):
            m = fn(df.iloc[tr_idx].copy())
            oof_probs[va_idx] = utils.predict_proba_classes(m, df.iloc[va_idx].copy())
        raw_preds = np.argmax(oof_probs, axis=1)
        mult = utils.tune_class_multipliers(y_all, oof_probs)
        tuned_preds = np.argmax(oof_probs * mult, axis=1)

        raw_bacc = balanced_accuracy_score(y_all, raw_preds)
        tuned_bacc = balanced_accuracy_score(y_all, tuned_preds)
        results.append((label, raw_bacc, tuned_bacc))
        oof_store[label] = (raw_preds, tuned_preds)
        print(f"{label.replace(chr(10), ' '):<35} | Raw BAcc: {raw_bacc:.4f} | Tuned BAcc: {tuned_bacc:.4f}")

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    x = np.arange(len(results))
    raw_vals = [r[1] for r in results]
    tuned_vals = [r[2] for r in results]

    b1 = ax.bar(x - 0.18, raw_vals, width=0.34, color="#7fa6c9", label="Raw Argmax BAcc")
    b2 = ax.bar(x + 0.18, tuned_vals, width=0.34, color="#1f4e78", label="Prior-Tuned BAcc")
    ax.axhline(0.25, color="#b81d13", linestyle="--", linewidth=1.1, label="Random Baseline (0.250)")

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.008, f"{h:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in results])
    ax.set_ylim(0, max(tuned_vals) * 1.22)
    ax.set_ylabel("5-Fold Stratified OOF Balanced Accuracy")
    ax.set_title("Model Family Comparison on Task 2 (Raw vs. Prior-Tuned BAcc)")
    ax.legend(frameon=False, loc="upper right")
    save_fig(fig, out_dir, "11_comparacao_modelos_bacc.png")

    # 12. Confusion matrices (row-normalized = per-class recall) for the winning model
    best_label, best_raw, best_tuned = max(results, key=lambda r: r[2])
    raw_p, tuned_p = oof_store[best_label]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4))
    for ax, preds, title in [
        (axes[0], raw_p, f"Before Prior Tuning (BAcc = {best_raw:.4f})"),
        (axes[1], tuned_p, f"After Prior Tuning (BAcc = {best_tuned:.4f})"),
    ]:
        cm_norm = confusion_matrix(y_all, preds, normalize="true")
        ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(["PN0", "PN1", "PN2", "PN3"])
        ax.set_yticklabels(["PN0", "PN1", "PN2", "PN3"])
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("True Class")
        ax.set_title(title, fontsize=10)
        for r in range(4):
            for c in range(4):
                val = cm_norm[r, c]
                ax.text(
                    c, r, f"{val * 100:.1f}%", ha="center", va="center", fontsize=8.5,
                    color="white" if val > 0.55 else "black", fontweight="bold" if r == c else "normal"
                )

    clean_winner = best_label.replace("\n", " ")
    fig.suptitle(f"Row-Normalized Confusion Matrices (Per-Class Recall) — {clean_winner}", fontweight="bold", y=1.02)
    save_fig(fig, out_dir, "12_matrizes_confusao_task2.png")


def main() -> None:
    df = pd.read_excel(locate_dataset(), engine="openpyxl")
    df.columns = [str(c).strip().replace(" ", "_") for c in df.columns]
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(by=["Date", "spatial_cluster"]).reset_index(drop=True)

    out_dir = HERE.parent / "figures_task2"
    out_dir.mkdir(exist_ok=True)

    plot_temporal_and_spatial_eda(df, out_dir)
    plot_missingness_analysis(df, out_dir)
    plot_distributions_and_seasonality(df, out_dir)
    plot_lag_and_collinearity_heatmaps(df, out_dir)
    plot_validation_and_model_results(df, out_dir)
    print(f"\nAll 12 high-resolution figures saved to: {out_dir}")


if __name__ == "__main__":
    main()
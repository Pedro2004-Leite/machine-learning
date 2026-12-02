import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TARGET_COL = "PN"


def locate_dataset() -> Path:
    filename = "classification_task2_train.xlsx"
    search_roots = [Path.cwd(), Path(__file__).resolve().parent, *Path(__file__).resolve().parents[:4]]
    for base in search_roots:
        for candidate in (base / filename, base / "data" / filename):
            if candidate.exists():
                return candidate
    raise FileNotFoundError(f"Dataset '{filename}' not found.")


def parse_variable_families(columns: list[str]) -> dict[str, list[tuple[int, str]]]:
    """Group lagged columns by base variable name and lag index."""
    families: dict[str, list[tuple[int, str]]] = {}
    pattern = re.compile(r"^(.+)_lag(\d+)$")
    for col in columns:
        match = pattern.match(col)
        if match:
            base_name = match.group(1)
            lag_idx = int(match.group(2))
            families.setdefault(base_name, []).append((lag_idx, col))
    for base_name in families:
        families[base_name].sort(key=lambda item: item[0])
    return families


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) == 2 else locate_dataset()
    df = pd.read_excel(path, engine="openpyxl")
    df.columns = [str(c).strip().replace(" ", "_") for c in df.columns]

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])

    print("=" * 90)
    print(f"1. DATASET OVERVIEW | Rows: {len(df)} | Columns: {df.shape[1]}")
    print("=" * 90)
    if "Date" in df.columns:
        print(f"Date range: {df['Date'].min().date()} -> {df['Date'].max().date()}")
        is_sorted = df.equals(df.sort_values(by=["Date", "spatial_cluster"]))
        dup_count = df.duplicated(subset=["Date", "spatial_cluster"]).sum()
        print(f"Sorted by (Date, spatial_cluster): {is_sorted} | Duplicates: {dup_count}")

    non_lag_cols = [c for c in df.columns if "_lag" not in c]
    print(f"Non-lag columns ({len(non_lag_cols)}): {non_lag_cols}")

    print("\n" + "=" * 90)
    print("2. TARGET DISTRIBUTION (PN) ACROSS TIME, SEASON, AND SPATIAL CLUSTERS")
    print("=" * 90)
    counts = df[TARGET_COL].value_counts().sort_index()
    pct = 100.0 * counts / len(df)
    print(pd.DataFrame({"count": counts, "pct": pct}).to_string(float_format=lambda x: f"{x:.2f}"))

    print("\n[PN Counts by Year]")
    print(pd.crosstab(df["Year"], df[TARGET_COL], margins=True))

    print("\n[PN Row % by Season]")
    print((pd.crosstab(df["Season"], df[TARGET_COL], normalize="index") * 100.0).to_string(float_format=lambda x: f"{x:.1f}"))

    print("\n[PN Counts by spatial_cluster]")
    print(pd.crosstab(df["spatial_cluster"], df[TARGET_COL], margins=True))

    print("\n" + "=" * 90)
    print("3. VARIABLE FAMILIES, LAG RANGES, AND MISSINGNESS STRUCTURE")
    print("=" * 90)
    families = parse_variable_families(list(df.columns))
    family_rows = []
    for base_name, items in sorted(families.items()):
        lags = [idx for idx, _ in items]
        cols = [col for _, col in items]
        miss_mean = float(df[cols].isna().mean().mean() * 100.0)
        miss_lag0 = float(df[cols[0]].isna().mean() * 100.0)
        family_rows.append({
            "family": base_name,
            "n_lags": len(lags),
            "min_lag": min(lags),
            "max_lag": max(lags),
            "lag0_miss_%": miss_lag0,
            "avg_miss_%": miss_mean,
        })
    fam_df = pd.DataFrame(family_rows).sort_values(by=["avg_miss_%", "family"])
    print(fam_df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    print("\n[Missingness % of Lag-0 Features by PN Class]")
    lag0_cols = [items[0][1] for _, items in sorted(families.items())]
    miss_by_pn = df.groupby(TARGET_COL)[lag0_cols].apply(lambda g: g.isna().mean() * 100.0)
    print(miss_by_pn.T.to_string(float_format=lambda x: f"{x:.1f}"))

    print("\n" + "=" * 90)
    print("4. TOP 25 FEATURES BY SPEARMAN CORRELATION WITH ORDINAL TARGET (PN)")
    print("=" * 90)
    numeric_cols = [c for c in df.columns if c not in {"Date", "Season", TARGET_COL} and pd.api.types.is_numeric_dtype(df[c])]
    corrs = {}
    target_series = df[TARGET_COL]
    for col in numeric_cols:
        valid = df[col].notna()
        if valid.sum() >= 30 and df.loc[valid, col].nunique() > 1:
            corrs[col] = float(df.loc[valid, col].corr(target_series.loc[valid], method="spearman"))

    corr_series = pd.Series(corrs)
    top_abs = corr_series.reindex(corr_series.abs().sort_values(ascending=False).index).head(25)
    top_df = pd.DataFrame({
        "spearman_r": top_abs,
        "abs_r": top_abs.abs(),
        "valid_n": [int(df[c].notna().sum()) for c in top_abs.index],
        "miss_%": [float(df[c].isna().mean() * 100.0) for c in top_abs.index],
    })
    print(top_df.to_string(float_format=lambda x: f"{x:.3f}"))

    print("\n" + "=" * 90)
    print("5. BEST LAG PER VARIABLE FAMILY (HIGHEST |SPEARMAN R|)")
    print("=" * 90)
    best_per_fam = []
    for base_name, items in sorted(families.items()):
        fam_cols = [col for _, col in items if col in corr_series.index]
        if fam_cols:
            best_col = max(fam_cols, key=lambda c: abs(corr_series[c]))
            best_per_fam.append({
                "family": base_name,
                "best_lag_col": best_col,
                "spearman_r": corr_series[best_col],
                "valid_n": int(df[best_col].notna().sum()),
            })
    best_fam_df = pd.DataFrame(best_per_fam).sort_values(by="spearman_r", key=abs, ascending=False)
    print(best_fam_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
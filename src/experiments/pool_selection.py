"""
Apply the statistical filter (near-constant + near-duplicate, train cutoffs) to the full candidate pool
(ALL_GROUPS in src/features/feature_builder.py). The kept list is SELECTED_FEATURES in src/features/production.py.

Usage: python -m src.experiments.pool_selection
"""
import logging

import pandas as pd

from src.config.settings import time_config
from src.experiments.common import EXP_DIR, Dataset, setup_logging
from src.experiments.feature_selection import statistical_filter

logger = logging.getLogger("experiments.pool_selection")


def write_report(info: pd.DataFrame) -> None:
    """Markdown summary of the filter: totals, original vs EDA-derived, and per group."""
    n_const = int((info["stage1"] == "near-constant").sum())
    n_dup = int(info["stage1"].str.startswith("duplicate").sum())
    n_kept = int(info["kept"].sum())
    by_origin = info.groupby("new")["kept"].agg(["count", "sum"])
    by_group = (info.groupby("group")["kept"].agg(["count", "sum"])
                .assign(dropped=lambda d: d["count"] - d["sum"])
                .sort_values(["dropped", "count"], ascending=False))

    lines = [
        "# Statistical filter over the full feature pool (train cutoffs)",
        "",
        f"Pool: **{len(info)}** candidates. Dropped {n_const} near-constant (> 99% one value) and "
        f"{n_dup} near-duplicates (|Spearman| > 0.95; of each pair the feature with the higher mutual "
        f"information with the label is kept). **Kept: {n_kept}** (`SELECTED_FEATURES` in "
        "`src/features/production.py`).",
        "",
        "| Origin | Candidates | Kept |",
        "| :--- | :---: | :---: |",
    ]
    for is_new, row in by_origin.iterrows():
        label = "EDA-derived (`eda_*` groups)" if is_new else "Original pool"
        lines.append(f"| {label} | {row['count']} | {row['sum']} |")
    lines += ["", "| Group | Candidates | Kept | Dropped |", "| :--- | :---: | :---: | :---: |"]
    for group, row in by_group.iterrows():
        lines.append(f"| {group} | {row['count']} | {row['sum']} | {row['dropped']} |")
    lines += ["", "Per-feature detail: `full_pool_selection.csv`."]
    (EXP_DIR / "full_pool_selection.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    setup_logging()
    Xtr, ytr = Dataset(extended=True).build(time_config.train_cutoffs)
    kept, info = statistical_filter(Xtr, ytr)
    info["kept"] = info["stage1"] == "kept"
    info["new"] = info["group"].str.startswith("eda_")
    info.to_csv(EXP_DIR / "full_pool_selection.csv")
    write_report(info)
    logger.info(f"Pool: {len(info)} candidates -> {len(kept)} kept")
    return kept, info


if __name__ == "__main__":
    main()

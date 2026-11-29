"""
Apply the statistical filter (near-constant + near-duplicate, train cutoffs) to the full candidate pool
(ALL_GROUPS in src/features/feature_builder.py). The kept list is SELECTED_FEATURES in src/features/production.py.

Usage: python -m src.experiments.pool_selection
"""
import logging

from src.config.settings import time_config
from src.experiments.common import EXP_DIR, Dataset, setup_logging
from src.experiments.feature_selection import statistical_filter

logger = logging.getLogger("experiments.pool_selection")


def main():
    setup_logging()
    Xtr, ytr = Dataset(extended=True).build(time_config.train_cutoffs)
    kept, info = statistical_filter(Xtr, ytr)
    info["kept"] = info["stage1"] == "kept"
    info["new"] = info["group"].str.startswith("eda_")
    info.to_csv(EXP_DIR / "full_pool_selection.csv")
    logger.info(f"Pool: {len(info)} candidates -> {len(kept)} kept")
    return kept, info


if __name__ == "__main__":
    main()

"""
High-Performance Data Ingestion and Cleansing Module
Dunnhumby The Complete Journey Dataset
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, Optional, Any
import logging

from src.config.settings import dataset_config, OUTPUT_DIR

# Library module: logging is configured by the entry points (pipelines / reporting), not on import.
logger = logging.getLogger(__name__)


def load_raw_transactions(file_path: Optional[Path] = None) -> pd.DataFrame:
    """
    Load transactions with optimized memory downcasting.
    Reduces RAM footprint from ~350MB to ~70MB.
    """
    path = file_path or dataset_config.transaction_file
    logger.info(f"Loading transactions from {path}...")
    
    dtypes = {
        "household_key": "uint16",
        "BASKET_ID": "uint64",
        "DAY": "uint16",
        "PRODUCT_ID": "uint32",
        "QUANTITY": "int32",
        "SALES_VALUE": "float32",
        "STORE_ID": "uint16",
        "RETAIL_DISC": "float32",
        "TRANS_TIME": "uint16",
        "WEEK_NO": "uint8",
        "COUPON_DISC": "float32",
        "COUPON_MATCH_DISC": "float32",
    }
    
    df = pd.read_csv(path, dtype=dtypes)
    logger.info(f"Loaded {len(df):,} transactions across {df['household_key'].nunique():,} households.")
    return df


def load_products(file_path: Optional[Path] = None) -> pd.DataFrame:
    """Load product catalog metadata."""
    path = file_path or dataset_config.product_file
    dtypes = {
        "PRODUCT_ID": "uint32",
        "MANUFACTURER": "category",
        "DEPARTMENT": "category",
        "BRAND": "category",
        "COMMODITY_DESC": "category",
        "SUB_COMMODITY_DESC": "category",
    }
    df = pd.read_csv(path, dtype=dtypes)
    logger.info(f"Loaded {len(df):,} products across {df['DEPARTMENT'].nunique():,} departments.")
    return df


def load_demographics(file_path: Optional[Path] = None) -> pd.DataFrame:
    """
    Load household demographics (801 households available).
    Maps ordinal classifications into readable categories.
    """
    path = file_path or dataset_config.demographic_file
    df = pd.read_csv(path)
    df["household_key"] = df["household_key"].astype("uint16")
    logger.info(f"Loaded demographics for {len(df):,} households ({len(df)/2500*100:.1f}% coverage).")
    return df


def load_campaigns() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load campaign descriptions and household-campaign assignments."""
    df_desc = pd.read_csv(dataset_config.campaign_desc_file)
    df_table = pd.read_csv(dataset_config.campaign_table_file)
    df_table["household_key"] = df_table["household_key"].astype("uint16")
    logger.info(f"Loaded {len(df_desc)} campaigns assigned to {df_table['household_key'].nunique()} households.")
    return df_desc, df_table


def load_coupons() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load coupon mappings and historical coupon redemptions."""
    df_coupon = pd.read_csv(dataset_config.coupon_file)
    initial_coupons = len(df_coupon)
    df_coupon = df_coupon.drop_duplicates()
    dups_removed = initial_coupons - len(df_coupon)

    df_redempt = pd.read_csv(dataset_config.coupon_redempt_file)
    df_redempt["household_key"] = df_redempt["household_key"].astype("uint16")
    df_redempt["DAY"] = df_redempt["DAY"].astype("uint16")
    logger.info(f"Loaded {len(df_coupon):,} unique coupon-product mappings (cleaned {dups_removed:,} exact duplicates) and {len(df_redempt):,} redemption events.")
    return df_coupon, df_redempt


GAS_DEPARTMENT = "KIOSK-GAS"
PRIVATE_BRAND = "Private"


def day_to_week(day):
    """Map Dunnhumby DAY to WEEK_NO (verified 100% against transaction_data)."""
    return (day + 1) // 7 + 1


def perishable_mask(df_prod: pd.DataFrame) -> pd.Series:
    """True for fresh-food products: fresh departments + dairy/eggs/bread commodities inside GROCERY."""
    dept = df_prod["DEPARTMENT"].astype(str)
    commodity = df_prod["COMMODITY_DESC"].astype(str)
    return dept.isin(dataset_config.perishable_departments) | (
        (dept == "GROCERY") & commodity.isin(dataset_config.perishable_grocery_commodities))


def _attach_product_attributes(df_trans: pd.DataFrame, df_prod: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Add line-level product flags (perishable, gas, private label, department)."""
    if df_prod is None:
        df_trans["is_perishable"] = False
        df_trans["is_gas"] = False
        df_trans["is_private"] = False
        df_trans["DEPARTMENT"] = pd.Categorical([None] * len(df_trans))
        return df_trans

    prod = df_prod.set_index("PRODUCT_ID")
    perish_ids = set(df_prod.loc[perishable_mask(df_prod), "PRODUCT_ID"])
    gas_ids = set(df_prod.loc[df_prod["DEPARTMENT"] == GAS_DEPARTMENT, "PRODUCT_ID"])
    private_ids = set(df_prod.loc[df_prod["BRAND"] == PRIVATE_BRAND, "PRODUCT_ID"])

    df_trans["is_perishable"] = df_trans["PRODUCT_ID"].isin(perish_ids)
    df_trans["is_gas"] = df_trans["PRODUCT_ID"].isin(gas_ids)
    df_trans["is_private"] = df_trans["PRODUCT_ID"].isin(private_ids)
    df_trans["DEPARTMENT"] = df_trans["PRODUCT_ID"].map(prod["DEPARTMENT"])
    return df_trans


def build_basket_dataset(df_trans: pd.DataFrame, df_prod: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """
    Aggregate line-level transaction receipt rows into trip-level Baskets.
    Cleans out negative/void transactions and computes basket anatomy metrics:
    spend, items, department breadth, gas-only flag, private-label / perishable
    spend and coupon usage.
    """
    logger.info("Aggregating transactions into trip-level Baskets...")
    df_trans = _attach_product_attributes(df_trans, df_prod)

    # Line-level spend components (computed before aggregation)
    df_trans["private_value"] = np.where(df_trans["is_private"], df_trans["SALES_VALUE"], 0.0).astype("float32")
    df_trans["perishable_value"] = np.where(df_trans["is_perishable"], df_trans["SALES_VALUE"], 0.0).astype("float32")

    # Trip-level aggregation
    baskets = df_trans.groupby(["household_key", "BASKET_ID", "DAY", "STORE_ID"], observed=True).agg(
        basket_spend=("SALES_VALUE", "sum"),
        basket_items=("QUANTITY", "sum"),
        distinct_items=("PRODUCT_ID", "nunique"),
        retail_discount=("RETAIL_DISC", "sum"),
        coupon_discount=("COUPON_DISC", "sum"),
        has_perishable=("is_perishable", "any"),
        n_departments=("DEPARTMENT", "nunique"),
        is_gas_only=("is_gas", "all"),
        private_spend=("private_value", "sum"),
        perishable_spend=("perishable_value", "sum"),
        trans_time=("TRANS_TIME", "first"),
        week_no=("WEEK_NO", "first"),
    ).reset_index()
    if df_prod is None:
        baskets["is_gas_only"] = False
    baskets["used_coupon"] = baskets["coupon_discount"] < 0

    # Clean non-positive spend trips (refunds/voids)
    initial_count = len(baskets)
    baskets = baskets[baskets["basket_spend"] > 0].copy()
    baskets.sort_values(["household_key", "DAY"], inplace=True)

    logger.info(f"Cleaned {initial_count - len(baskets):,} non-positive trips. Remaining valid baskets: {len(baskets):,}.")

    # Calculate inter-trip interval (days since previous trip for the same household)
    baskets["prev_day"] = baskets.groupby("household_key")["DAY"].shift(1)
    baskets["inter_trip_days"] = baskets["DAY"] - baskets["prev_day"]
    baskets["inter_shopping_day_gap"] = add_shopping_day_gaps(baskets)

    return baskets


def add_shopping_day_gaps(baskets: pd.DataFrame) -> pd.Series:
    """
    Gap in days between DISTINCT shopping days of a household, stored on the
    first basket of each shopping day (NaN on same-day repeat baskets and on a
    household's first shopping day).

    `inter_trip_days` is 0 for the 50K+ same-day second baskets; using it as a
    purchase cadence gives a median cycle of 0 days for frequent shoppers and
    an urgency ratio of up to ~1.8e7. Cadence features use this column instead.
    """
    first_of_day = ~baskets.duplicated(["household_key", "DAY"])
    days = baskets.loc[first_of_day, ["household_key", "DAY"]]
    gaps = days.groupby("household_key")["DAY"].diff()
    return gaps.reindex(baskets.index)


def build_household_department_days(df_trans: pd.DataFrame, df_prod: pd.DataFrame) -> pd.DataFrame:
    """
    Compact (household_key, DAY, DEPARTMENT) table of positive-spend purchases,
    used for point-in-time category-breadth features (distinct departments
    bought in a trailing window).
    """
    dept = df_trans["PRODUCT_ID"].map(df_prod.set_index("PRODUCT_ID")["DEPARTMENT"])
    out = pd.DataFrame({
        "household_key": df_trans["household_key"],
        "DAY": df_trans["DAY"],
        "DEPARTMENT": dept,
    })[df_trans["SALES_VALUE"].values > 0].dropna().drop_duplicates()
    out["DEPARTMENT"] = out["DEPARTMENT"].astype("category").cat.codes.astype("int16")
    logger.info(f"Built household-department-day table: {len(out):,} rows.")
    return out.reset_index(drop=True)


PRODUCT_CATEGORIES = ["produce", "meat_seafood", "dairy_eggs", "bakery_deli", "frozen", "grocery_dry", "drug_gm", "gas"]


def product_category(df_prod: pd.DataFrame) -> pd.Series:
    """
    Map each product to one of 8 shopping categories (NaN = other / not used).
    Dairy, eggs and bread sit inside GROCERY in this dataset, so they are split out by commodity,
    consistent with the fresh-food definition (`perishable_mask`).
    """
    dept = df_prod["DEPARTMENT"].astype(str)
    com = df_prod["COMMODITY_DESC"].astype(str)
    grocery = dept == "GROCERY"
    bread = {"BAKED BREAD/BUNS/ROLLS", "BAKED SWEET GOODS"}
    dairy = set(dataset_config.perishable_grocery_commodities) - bread
    frozen = com.str.contains(r"^FRZN|^FROZEN|ICE CREAM", regex=True)
    cat = pd.Series(np.nan, index=df_prod.index, dtype=object)
    cat[dept == "PRODUCE"] = "produce"
    cat[dept.isin(["MEAT", "MEAT-PCKGD", "SEAFOOD", "SEAFOOD-PCKGD"])] = "meat_seafood"
    cat[grocery & com.isin(dairy)] = "dairy_eggs"
    cat[dept.isin(["PASTRY", "DELI", "SALAD BAR"]) | (grocery & com.isin(bread))] = "bakery_deli"
    cat[grocery & frozen & cat.isna()] = "frozen"
    cat[grocery & cat.isna()] = "grocery_dry"
    cat[dept == "DRUG GM"] = "drug_gm"
    cat[dept == GAS_DEPARTMENT] = "gas"
    return cat


def build_household_category_days(df_trans: pd.DataFrame, df_prod: pd.DataFrame) -> pd.DataFrame:
    """
    (household_key, DAY, category, spend) for positive-spend purchase lines, aggregated per day.
    Used for point-in-time per-category recency and spend-share features.
    """
    cat = df_trans["PRODUCT_ID"].map(pd.Series(product_category(df_prod).values, index=df_prod["PRODUCT_ID"]))
    out = pd.DataFrame({"household_key": df_trans["household_key"].values, "DAY": df_trans["DAY"].values,
                        "category": cat.values, "spend": df_trans["SALES_VALUE"].values})
    out = out[(out["spend"] > 0) & out["category"].notna()]
    out = out.groupby(["household_key", "DAY", "category"], as_index=False)["spend"].sum()
    logger.info(f"Built household-category-day table: {len(out):,} rows.")
    return out


def load_causal_store_week(file_path: Optional[Path] = None, cache_path: Optional[Path] = None) -> pd.DataFrame:
    """
    Aggregate causal_data.csv (36.8M product-store-week rows) to store-week
    in-store display / mailer intensity, using Polars lazy streaming.
    The result (~10K rows) is cached as parquet in the data/ directory.
    """
    path = file_path or dataset_config.causal_file
    cache = cache_path or (OUTPUT_DIR / "causal_store_week.parquet")
    if cache.exists():
        return pd.read_parquet(cache)

    import polars as pl
    logger.info(f"Aggregating causal data from {path} (first run, will be cached)...")
    agg = (
        pl.scan_csv(path, schema_overrides={"display": pl.Utf8, "mailer": pl.Utf8})
        .group_by(["STORE_ID", "WEEK_NO"])
        .agg(
            (pl.col("display") != "0").sum().alias("display_items"),
            (pl.col("mailer") != "0").sum().alias("mailer_items"),
        )
        .collect()
        .to_pandas()
    )
    cache.parent.mkdir(parents=True, exist_ok=True)
    agg.to_parquet(cache, index=False)
    logger.info(f"Cached {len(agg):,} store-week causal rows to {cache}.")
    return agg


class DataLoader:
    """Convenience wrapper for unified dataset ingestion and preparation."""

    @classmethod
    def load_all(cls) -> Dict[str, Any]:
        """Loads all relational tables with optimized data types."""
        trans = load_raw_transactions()
        prods = load_products()
        demos = load_demographics()
        camp_desc, camp_table = load_campaigns()
        coupon, coupon_redempt = load_coupons()
        return {
            "transactions": trans,
            "products": prods,
            "demographics": demos,
            "campaign_desc": camp_desc,
            "campaigns": camp_table,
            "coupons": coupon,
            "redemptions": coupon_redempt,
        }

    @classmethod
    def load_causal_store_week(cls) -> pd.DataFrame:
        """Store-week display/mailer intensity aggregated from causal_data.csv."""
        return load_causal_store_week()

    @classmethod
    def build_trip_level_baskets(cls, trans_df: pd.DataFrame, product_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Aggregates raw item transactions into trip-level basket summaries."""
        return build_basket_dataset(trans_df, product_df)

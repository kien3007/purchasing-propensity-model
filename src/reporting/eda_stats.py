"""
Data-driven EDA statistics behind the EDA slide figures.

Every number shown in figures 11, 12, 13, 28, 29, 30, 31, 32 (previously hard-coded in
untracked scripts) is computed here from the raw Dunnhumby tables, following the SQL
definitions of notebooks/01_eda_and_data_quality.ipynb.

Conventions
-----------
- Label: household shops (any basket > $0) in (t0, t0 + 14].
- "Pooled" statistics are the mean over the 5 EDA cutoffs t0 in {250, 350, 450, 550, 650}
  of each group's household count and purchase rate (same convention as figures 01, 05, 10
  and NB01's campaign analysis).
- Population: all 2,500 households that appear in the transaction table.
"""
from typing import Callable, Dict, List

import numpy as np
import pandas as pd

EDA_CUTOFFS: List[int] = [250, 350, 450, 550, 650]
HORIZON = 14


class EDAData:
    """Raw tables plus the cleaned trip-level baskets, loaded once."""

    def __init__(self, transactions, products, demographics, campaigns, campaign_desc, redemptions, baskets):
        self.trans = transactions
        self.prod = products
        self.demo = demographics
        # campaign_table already carries DESCRIPTION (TypeA/B/C); take only the dates from campaign_desc
        self.camp = campaigns.merge(campaign_desc[["CAMPAIGN", "START_DAY", "END_DAY"]], on="CAMPAIGN", how="inner")
        self.redempt = redemptions
        self.baskets = baskets
        self.households = np.sort(transactions["household_key"].unique())

    @classmethod
    def load(cls) -> "EDAData":
        from src.data.loader import DataLoader
        d = DataLoader.load_all()
        baskets = DataLoader.build_trip_level_baskets(d["transactions"].copy(), d["products"])
        return cls(d["transactions"], d["products"], d["demographics"], d["campaigns"],
                   d["campaign_desc"], d["redemptions"], baskets)

    def buyers(self, t0: int) -> set:
        b = self.baskets
        return set(b.loc[(b["DAY"] > t0) & (b["DAY"] <= t0 + HORIZON), "household_key"])


def _pooled(data: EDAData, group_fn: Callable[[int], pd.Series], order: List[str],
            cutoffs: List[int] = EDA_CUTOFFS, keep: Callable[[pd.Series], pd.Series] = None) -> pd.DataFrame:
    """group_fn(t0) -> Series indexed by household_key with a group label (NaN = excluded)."""
    rows = []
    for t0 in cutoffs:
        g = group_fn(t0).reindex(data.households)
        y = pd.Series(data.households, index=data.households).isin(data.buyers(t0))
        df = pd.DataFrame({"group": g, "y": y.to_numpy()}, index=data.households).dropna(subset=["group"])
        s = df.groupby("group")["y"].agg(["size", "mean"])
        s["t0"] = t0
        rows.append(s)
    out = pd.concat(rows).groupby(level=0).agg(n=("size", "mean"), p=("mean", "mean"))
    out["p"] *= 100
    return out.reindex(order)


def base_rate(data: EDAData, cutoffs: List[int] = EDA_CUTOFFS) -> float:
    return float(np.mean([len(data.buyers(t0)) / len(data.households) for t0 in cutoffs]) * 100)


# ---------------------------------------------------------------- figure 12
def campaign_by_type(data: EDAData) -> pd.DataFrame:
    """Active campaign at t0 (priority A > B > C), NB01 cell 37."""
    def grp(t0):
        c = data.camp[(data.camp["START_DAY"] <= t0) & (data.camp["END_DAY"] >= t0)]
        types = c.groupby("household_key")["DESCRIPTION"].apply(set)
        lab = types.map(lambda s: "Loại A" if "TypeA" in s else "Loại B" if "TypeB" in s else "Loại C")
        return lab.reindex(data.households).fillna("Không có chiến dịch")
    return _pooled(data, grp, ["Không có chiến dịch", "Loại C", "Loại B", "Loại A"])


def coupon_redemption_groups(data: EDAData) -> pd.DataFrame:
    """Coupon redemptions in (t0-180, t0], NB01 cell 39."""
    def grp(t0):
        r = data.redempt[(data.redempt["DAY"] > t0 - 180) & (data.redempt["DAY"] <= t0)]
        n = r.groupby("household_key").size().reindex(data.households).fillna(0)
        return pd.Series(np.where(n == 0, "0 lần", np.where(n <= 2, "1 - 2 lần", "≥ 3 lần")), index=data.households)
    return _pooled(data, grp, ["0 lần", "1 - 2 lần", "≥ 3 lần"])


def campaign_redemption_rate(data: EDAData) -> pd.DataFrame:
    """Share of (household, campaign) targetings with >= 1 redemption, by campaign type (NB01 df_conv)."""
    t = data.camp[["household_key", "CAMPAIGN", "DESCRIPTION"]].drop_duplicates()
    red = data.redempt[["household_key", "CAMPAIGN"]].drop_duplicates()
    red["redeemed"] = True
    m = t.merge(red, on=["household_key", "CAMPAIGN"], how="left").fillna({"redeemed": False})
    out = m.groupby("DESCRIPTION")["redeemed"].agg(["size", "sum", "mean"])
    out["mean"] *= 100
    return out.rename(columns={"size": "targetings", "sum": "redeemed", "mean": "rate_pct"})


# ---------------------------------------------------------------- figure 13
def _window(data: EDAData, t0: int, days: int) -> pd.DataFrame:
    b = data.baskets
    return b[(b["DAY"] > t0 - days) & (b["DAY"] <= t0)]


def store_loyalty_groups(data: EDAData) -> pd.DataFrame:
    """Primary-store share of 90-day spend (NB01 cell 41)."""
    def grp(t0):
        w = _window(data, t0, 90)
        s = w.groupby(["household_key", "STORE_ID"])["basket_spend"].sum()
        ratio = s.groupby(level=0).max() / s.groupby(level=0).sum()
        lab = pd.Series(np.select([ratio >= 0.8, ratio >= 0.5], ["Tập trung cao", "Trung bình"], "Phân tán"), index=ratio.index)
        return lab.reindex(data.households).fillna("Không mua")
    return _pooled(data, grp, ["Không mua", "Tập trung cao", "Trung bình", "Phân tán"])


def household_size_groups(data: EDAData) -> pd.DataFrame:
    """Household size (classification_4) incl. UNKNOWN for the 1,699 households without demographics."""
    size = data.demo.set_index("household_key")["classification_4"].astype(str)
    mapping = {"1": "1 - 2 người", "2": "1 - 2 người", "3": "3 - 4 người", "4": "3 - 4 người", "5+": "≥ 5 người"}
    lab = size.map(mapping).reindex(data.households).fillna("UNKNOWN")
    return _pooled(data, lambda t0: lab, ["1 - 2 người", "3 - 4 người", "≥ 5 người", "UNKNOWN"])


def known_vs_unknown_demographics(data: EDAData) -> pd.DataFrame:
    known = pd.Series(data.households, index=data.households).isin(set(data.demo["household_key"]))
    lab = pd.Series(np.where(known, "Có nhân khẩu học", "UNKNOWN"), index=data.households)
    out = _pooled(data, lambda t0: lab, ["Có nhân khẩu học", "UNKNOWN"])
    trips = data.baskets.groupby("household_key").size().reindex(data.households).fillna(0)
    out["trips_per_household"] = [trips[known.to_numpy()].mean(), trips[~known.to_numpy()].mean()]
    return out


# ---------------------------------------------------------------- figure 11
def stratified_spend_breadth(data: EDAData) -> Dict[str, pd.DataFrame]:
    """
    P(Y=1) by 90-day spend tier and by 90-day department breadth, within frequency tiers,
    among households with >= 1 basket in the 90 days (NB01 cells 31/35, strat. versions).
    """
    dept = data.trans[["BASKET_ID", "PRODUCT_ID"]].merge(data.prod[["PRODUCT_ID", "DEPARTMENT"]], on="PRODUCT_ID")
    dept = dept.merge(data.baskets[["BASKET_ID", "household_key", "DAY"]], on="BASKET_ID")
    freq_names = ["Tần suất thấp: 1-5 giỏ", "Tần suất vừa: 6-15 giỏ", "Tần suất cao: ≥16 giỏ"]
    spend_names = ["< $100", "$100 - $300", "$300 - $700", "≥ $700"]
    breadth_names = ["1 - 4 ngành", "5 - 10 ngành", "≥ 11 ngành"]
    rows_s, rows_b, active_rates = [], [], []
    for t0 in EDA_CUTOFFS:
        w = _window(data, t0, 90)
        f = w.groupby("household_key")["BASKET_ID"].nunique()
        sp = w.groupby("household_key")["basket_spend"].sum()
        dw = dept[(dept["DAY"] > t0 - 90) & (dept["DAY"] <= t0)]
        br = dw.groupby("household_key")["DEPARTMENT"].nunique().reindex(f.index).fillna(0)
        y = f.index.isin(data.buyers(t0))
        ft = pd.cut(f, [0, 5, 15, np.inf], labels=freq_names)
        st = pd.cut(sp, [-np.inf, 100, 300, 700, np.inf], right=False, labels=spend_names)
        bt = pd.cut(br, [0, 4, 10, np.inf], labels=breadth_names)
        df = pd.DataFrame({"f": ft, "s": st, "b": bt, "y": y}, index=f.index)
        active_rates.append(y.mean() * 100)
        for col, rows in [("s", rows_s), ("b", rows_b)]:
            g = df.groupby(["f", col], observed=True)["y"].agg(["size", "mean"])
            rows.append(g)
    out = {}
    for key, rows in [("spend", rows_s), ("breadth", rows_b)]:
        r = pd.concat(rows).groupby(level=[0, 1], observed=True).agg(n=("size", "mean"), p=("mean", "mean"))
        r["p"] *= 100
        out[key] = r
    out["active_base_rate"] = float(np.mean(active_rates))
    return out


# ---------------------------------------------------------------- figure 28
def regularity_tiers(data: EDAData, t0: int = 630) -> pd.DataFrame:
    """CV of gaps between distinct shopping days up to t0 (>= 5 gaps), NB01 cell 28."""
    t = data.trans[data.trans["SALES_VALUE"] > 0]
    days = t.loc[t["DAY"] <= t0, ["household_key", "DAY"]].drop_duplicates().sort_values(["household_key", "DAY"])
    days["gap"] = days.groupby("household_key")["DAY"].diff()
    st = days.dropna().groupby("household_key")["gap"].agg(["count", "mean", "std"])
    st = st[st["count"] >= 5]
    st["cv"] = st["std"] / st["mean"]
    buyers = set(t.loc[(t["DAY"] > t0) & (t["DAY"] <= t0 + HORIZON), "household_key"])
    st["y"] = st.index.isin(buyers)
    tier = pd.cut(st["cv"], [-np.inf, 0.65, 0.85, np.inf], labels=["Đều đặn", "Trung gian", "Thất thường"])
    out = st.groupby(tier, observed=True)["y"].agg(n="size", p="mean")
    out["p"] *= 100
    return out


# ---------------------------------------------------------------- figure 29
def gas_baskets(data: EDAData) -> Dict[str, object]:
    t = data.trans[data.trans["SALES_VALUE"] > 0][["BASKET_ID", "PRODUCT_ID", "SALES_VALUE"]]
    t = t.merge(data.prod[["PRODUCT_ID", "DEPARTMENT"]], on="PRODUCT_ID", how="left")
    g = t.groupby("BASKET_ID").agg(spend=("SALES_VALUE", "sum"), n_dept=("DEPARTMENT", "nunique"),
                                   has_gas=("DEPARTMENT", lambda x: (x == "KIOSK-GAS").any()))
    gas = g[g["has_gas"]]
    gas_only = gas[gas["n_dept"] == 1]
    one_dept = g[g["n_dept"] == 1]
    one_food = g[(g["n_dept"] == 1) & ~g["has_gas"]]
    return {
        "gas_baskets": len(gas), "gas_only": len(gas_only), "gas_plus_other": len(gas) - len(gas_only),
        "comp": pd.DataFrame({
            "mean": [gas_only["spend"].mean(), one_dept["spend"].mean(), one_food["spend"].mean()],
            "median": [gas_only["spend"].median(), one_dept["spend"].median(), one_food["spend"].median()],
        }, index=["gas_only", "one_dept_all", "one_dept_non_gas"]),
    }


# ---------------------------------------------------------------- figure 30
CROSS_SELL_PAIRS = [("DRY NOODLES/PASTA", "PASTA SAUCE"), ("CHEESE", "LUNCHMEAT"), ("BATH TISSUES", "PAPER TOWELS")]


def cross_sell_pairs(data: EDAData, pairs=CROSS_SELL_PAIRS) -> pd.DataFrame:
    """Attach rate P(B in basket | A in basket) vs base rate P(B in basket), over baskets with sales > 0."""
    t = data.trans[data.trans["SALES_VALUE"] > 0][["BASKET_ID", "PRODUCT_ID"]]
    t = t.merge(data.prod[["PRODUCT_ID", "COMMODITY_DESC"]], on="PRODUCT_ID", how="left")
    n_baskets = t["BASKET_ID"].nunique()
    rows = []
    for a, c in pairs:
        ba = set(t.loc[t["COMMODITY_DESC"] == a, "BASKET_ID"])
        bc = set(t.loc[t["COMMODITY_DESC"] == c, "BASKET_ID"])
        both = len(ba & bc)
        rows.append({"from": a, "to": c, "baskets_with_both": both,
                     "attach_pct": both / len(ba) * 100, "base_pct": len(bc) / n_baskets * 100})
    out = pd.DataFrame(rows)
    out["lift"] = out["attach_pct"] / out["base_pct"]
    return out


# ---------------------------------------------------------------- figure 31
MARKDOWN_DEPTS = ["GROCERY", "MEAT", "MEAT-PCKGD", "SEAFOOD-PCKGD"]


def markdown_by_department(data: EDAData) -> pd.DataFrame:
    """Shelf markdown (-RETAIL_DISC) by department; depth = markdown / (sales + markdown)."""
    t = data.trans.merge(data.prod[["PRODUCT_ID", "DEPARTMENT"]], on="PRODUCT_ID", how="left")
    g = t.groupby("DEPARTMENT", observed=True).agg(markdown=("RETAIL_DISC", lambda x: -x.sum()), sales=("SALES_VALUE", "sum"))
    g["depth_pct"] = g["markdown"] / (g["sales"] + g["markdown"]) * 100
    out = g.loc[MARKDOWN_DEPTS, ["markdown", "depth_pct"]].copy()
    out.loc["OTHER"] = [g.drop(index=MARKDOWN_DEPTS)["markdown"].sum(), np.nan]
    out["share_pct"] = out["markdown"] / g["markdown"].sum() * 100
    out.attrs["total_markdown"] = float(g["markdown"].sum())
    return out


# ---------------------------------------------------------------- figure 32
def within_household_coupon(data: EDAData) -> Dict[str, float]:
    """Households with both coupon and non-coupon baskets: mean of household-level mean basket value."""
    b = data.baskets.assign(coupon=data.baskets["coupon_discount"] < 0)
    per = b.groupby(["household_key", "coupon"])["basket_spend"].mean().unstack().dropna()
    return {
        "households": len(per),
        "coupon_mean": float(per[True].mean()),
        "no_coupon_mean": float(per[False].mean()),
        "ratio": float(per[True].mean() / per[False].mean()),
        "households_coupon_higher": int((per[True] > per[False]).sum()),
        "share_coupon_higher_pct": float((per[True] > per[False]).mean() * 100),
    }


# ---------------------------------------------------------------- figure 27
def weekly_panel(data: EDAData) -> pd.DataFrame:
    t = data.trans[data.trans["SALES_VALUE"] > 0]
    w = t.groupby("WEEK_NO").agg(active_hh=("household_key", "nunique"), total_sales=("SALES_VALUE", "sum"))
    return w


def panel_phases(data: EDAData) -> pd.DataFrame:
    w = weekly_panel(data)
    phase = pd.cut(w.index, [0, 10, 20, 1000], labels=["Tuần 1–10", "Tuần 11–20", "Tuần 21–102"])
    return w.groupby(phase, observed=True).mean()

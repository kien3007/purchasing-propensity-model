"""
Data-driven EDA statistics behind the EDA slide figures.

Every number shown in figures 11, 12, 13, 28, 29, 30, 31, 32 (previously hard-coded in
untracked scripts) is computed here from the raw Dunnhumby tables, following the SQL
definitions of notebooks/01_eda_and_data_quality.ipynb.

Conventions
-----------
- Label: household shops (any basket > $0) in (t0, t0 + H], H = prediction window (7 days).
- "Pooled" statistics are the mean over the 5 EDA cutoffs t0 in {250, 350, 450, 550, 650}
  of each group's household count and purchase rate (same convention as figures 01, 05, 10
  and NB01's campaign analysis).
- Population: all 2,500 households that appear in the transaction table.
"""
from typing import Callable, Dict, List

import numpy as np
import pandas as pd

from src.config.settings import time_config

EDA_CUTOFFS: List[int] = [250, 350, 450, 550, 650]
HORIZON = time_config.prediction_window_days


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
    freq_names = ["Tần suất thấp: 1-5 chuyến", "Tần suất vừa: 6-15 chuyến", "Tần suất cao: ≥16 chuyến"]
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


# ---------------------------------------------------------------- figure 05a: fresh-food definition
FRESH_GROUPS = {  # display group -> (departments, GROCERY commodities)
    "Rau củ quả": (["PRODUCE"], []),
    "Thịt tươi": (["MEAT"], []),
    "Thịt đóng gói": (["MEAT-PCKGD"], []),
    "Sữa, phô mai, sữa chua, bơ, trứng": ([], ["FLUID MILK PRODUCTS", "MILK BY-PRODUCTS", "CHEESE", "YOGURT",
                                           "BUTTER", "MISC. DAIRY", "EGGS"]),
    "Bánh mì, bánh ngọt": (["PASTRY"], ["BAKED BREAD/BUNS/ROLLS", "BAKED SWEET GOODS"]),
    "Đồ nguội, quầy salad": (["DELI", "SALAD BAR"], []),
    "Hải sản": (["SEAFOOD", "SEAFOOD-PCKGD"], []),
}


def perishable_definition(data: EDAData) -> Dict[str, object]:
    """Revenue share of each fresh / non-fresh group and share of baskets with at least one fresh item."""
    from src.data.loader import perishable_mask
    prod = data.prod.copy()
    prod["fresh"] = perishable_mask(prod)
    dept, com = prod["DEPARTMENT"].astype(str), prod["COMMODITY_DESC"].astype(str)
    group = pd.Series(None, index=prod.index, dtype=object)
    for name, (depts, comms) in FRESH_GROUPS.items():
        group[dept.isin(depts) | ((dept == "GROCERY") & com.isin(comms))] = name
    frozen = com.str.contains(r"^FRZN|^FROZEN|ICE CREAM", regex=True)
    group[group.isna() & (dept == "GROCERY") & frozen] = "Đồ đông lạnh"
    group[group.isna() & (dept == "GROCERY")] = "Đồ khô, đồ hộp, nước uống"
    group[group.isna() & (dept == "DRUG GM")] = "Hoá mỹ phẩm, gia dụng"
    group[group.isna() & (dept == "KIOSK-GAS")] = "Xăng"
    group[group.isna()] = "Khác"
    prod["group"] = group
    assert (prod["fresh"] == prod["group"].isin(list(FRESH_GROUPS))).all(), "groups must match perishable_mask"

    t = data.trans[data.trans["SALES_VALUE"] > 0][["BASKET_ID", "PRODUCT_ID", "SALES_VALUE"]]
    t = t.merge(prod[["PRODUCT_ID", "group", "fresh"]], on="PRODUCT_ID", how="left")
    t["fresh"] = t["fresh"].fillna(False).astype(bool)
    t["group"] = t["group"].fillna("Khác")
    total = t["SALES_VALUE"].sum()
    shares = (t.groupby("group")["SALES_VALUE"].sum() / total * 100).rename("revenue_pct").to_frame()
    shares["fresh"] = shares.index.isin(list(FRESH_GROUPS))
    return {
        "groups": shares.sort_values("revenue_pct", ascending=False),
        "fresh_revenue_pct": float(shares.loc[shares["fresh"], "revenue_pct"].sum()),
        "baskets_with_fresh_pct": float(t.groupby("BASKET_ID")["fresh"].any().mean() * 100),
    }


# ---------------------------------------------------------------- figure 22: RFM segments
RFM_END_DAY = 711
# (segment, rule shown on the slide); rules are checked in this order, first match wins
RFM_RULES = [
    ("VIP", "M ≥ 4.500 USD, R ≤ 14, F ≥ 80"),
    ("Khách thân thiết", "F ≥ 40, R ≤ 30"),
    ("Khách tiềm năng", "R ≤ 14 (F < 40)"),
    ("Nguy cơ rời bỏ", "M ≥ 2.500 USD, R > 30"),
    ("Khách ngủ đông", "R > 60"),
    ("Khách vãng lai", "còn lại (R 15–60)"),
]
RFM_ORDER = [name for name, _ in RFM_RULES]


def _rfm_segment(r: float, f: float, m: float) -> str:
    if m >= 4500 and r <= 14 and f >= 80:
        return "VIP"
    if f >= 40 and r <= 30:
        return "Khách thân thiết"
    if r <= 14:
        return "Khách tiềm năng"
    if m >= 2500 and r > 30:
        return "Nguy cơ rời bỏ"
    if r > 60:
        return "Khách ngủ đông"
    return "Khách vãng lai"


def rfm_households(data: EDAData) -> pd.DataFrame:
    """One row per household: R (days since last trip, at day 711), F (trips), M (total spend, USD), segment."""
    hh = data.baskets.groupby("household_key").agg(last=("DAY", "max"), F=("BASKET_ID", "nunique"),
                                                   M=("basket_spend", "sum"))
    hh["R"] = RFM_END_DAY - hh["last"]
    hh["segment"] = [_rfm_segment(r, f, m) for r, f, m in zip(hh["R"], hh["F"], hh["M"])]
    return hh[["R", "F", "M", "segment"]]


RFM_R_BINS = ([-1, 14, 30, 60, np.inf], ["0–14", "15–30", "31–60", "> 60"])   # same cut points as the rules
RFM_F_BINS = ([0, 39, 79, np.inf], ["< 40", "40–79", "≥ 80"])


def rfm_grid(data: EDAData) -> pd.DataFrame:
    """R-bin x F-bin cells: households, % of revenue and how many households of each segment fall in the cell."""
    hh = rfm_households(data)
    hh["R_bin"] = pd.cut(hh["R"], RFM_R_BINS[0], labels=RFM_R_BINS[1])
    hh["F_bin"] = pd.cut(hh["F"], RFM_F_BINS[0], labels=RFM_F_BINS[1])
    total = hh["M"].sum()
    rows = []
    for (rb, fb), g in hh.groupby(["R_bin", "F_bin"], observed=False):
        rows.append({"R_bin": rb, "F_bin": fb, "households": len(g), "revenue_pct": g["M"].sum() / total * 100,
                     "segments": g["segment"].value_counts().to_dict()})
    return pd.DataFrame(rows)


def rfm_segments(data: EDAData) -> pd.DataFrame:
    """Per segment: households, median R (days since last trip), F (trips), M (total spend, USD), shares."""
    hh = rfm_households(data)
    out = hh.groupby("segment").agg(households=("R", "size"), R_median=("R", "median"), F_median=("F", "median"),
                                    M_median=("M", "median"), M_total=("M", "sum"))
    out["hh_pct"] = out["households"] / len(hh) * 100
    out["revenue_pct"] = out["M_total"] / hh["M"].sum() * 100
    out["rule"] = out.index.map(dict(RFM_RULES))
    return out.reindex(RFM_ORDER)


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

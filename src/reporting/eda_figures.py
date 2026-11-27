"""
EDA figures for the full presentation deck that were corrected after the slide review:

- 03_day_of_week_distribution.png : baskets by DAY mod 7. The dataset does not document
  which weekday DAY 1 is, so weekdays are NOT named.
- 05_perishable_trigger_effect.png: (A) gap to the next basket after a basket with / without
  fresh food; (B) return rate in the prediction window by days since the last fresh-food purchase.
- 07_campaign_acceleration.png   : (A) gap between shopping days in vs out of campaigns; (B) trips
  per household targeted vs not (selection bias, so (A) is not a causal effect).
- 12_urgency_ratio_distribution.png: (A) distribution of the urgency ratio; (B) prediction-window
  return rate by urgency ratio (point-in-time features, training cutoffs).

Usage:
    python -m src.reporting.eda_figures
"""
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config.settings import time_config
from src.data.loader import DataLoader
from src.features.feature_builder import PointInTimeFeatureExtractor
from src.pipelines.train_pipeline import build_dataset_for_cutoffs
from src.reporting.model_figures import COLORS, GRID, INK, INK_2, _save, _style

logger = logging.getLogger(__name__)
BLUE = COLORS["LightGBM"]      # categorical slot 1
ORANGE = COLORS["Logistic_Regression"]  # categorical slot 2


def _rate_by_bins(x: pd.Series, y: pd.Series, edges, labels):
    g = pd.cut(x, edges, labels=labels, include_lowest=True)
    out = pd.DataFrame({"g": g, "y": y.to_numpy()}).groupby("g", observed=False)["y"].agg(["mean", "size"])
    return out


def fig03_weekday(baskets: pd.DataFrame):
    counts = baskets.groupby(baskets["DAY"] % 7).size().reindex(range(7))
    top2 = counts.nlargest(2).index
    others = counts.drop(top2).mean()
    fig, ax = plt.subplots(figsize=(10, 4.8))
    colors = [BLUE if i in top2 else "#9fb7d8" for i in counts.index]
    ax.bar(counts.index, counts.to_numpy() / 1000, width=0.62, color=colors, edgecolor="white", linewidth=2, zorder=3)
    for i, v in counts.items():
        ax.text(i, v / 1000 + 0.6, f"{v / 1000:.1f}k", ha="center", va="bottom", color=INK, fontsize=11, fontweight="bold")
    ax.axhline(others / 1000, color=INK_2, linestyle="--", linewidth=1.2, zorder=4,
               label=f"Trung bình 5 ngày còn lại: {others / 1000:.1f}k")
    ax.legend(loc="upper left")
    ax.set_xticks(range(7), [f"{i}" for i in range(7)])
    ax.set_xlabel("Vị trí ngày trong chu kỳ tuần (DAY mod 7). Bộ dữ liệu không công bố DAY 1 là thứ mấy")
    ax.set_ylabel("Số giỏ hàng (nghìn)")
    ax.set_ylim(0, counts.max() / 1000 * 1.15)
    ax.grid(axis="x", visible=False)
    _save(fig, "03_day_of_week_distribution.png")
    lift = counts.loc[top2].mean() / others - 1
    logger.info(f"weekday: top-2 positions {list(top2)} are +{lift:.1%} above the other five")
    return lift


def fig05_perishable(baskets: pd.DataFrame, X: pd.DataFrame, y: pd.Series):
    bb = baskets.sort_values(["household_key", "DAY"]).copy()
    bb["next_gap"] = bb.groupby("household_key")["DAY"].shift(-1) - bb["DAY"]
    stats = bb.dropna(subset=["next_gap"]).groupby("has_perishable")["next_gap"].agg(["median", "mean"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.9), gridspec_kw={"width_ratios": [1, 1.25]})
    x = np.arange(2)
    labels = ["Giỏ KHÔNG có đồ tươi", "Giỏ CÓ đồ tươi"]
    w = 0.36
    for k, (col, name, color) in enumerate([("median", "Trung vị", BLUE), ("mean", "Trung bình", ORANGE)]):
        vals = [stats.loc[False, col], stats.loc[True, col]]
        ax1.bar(x + (k - 0.5) * w, vals, width=w, color=color, edgecolor="white", linewidth=2, zorder=3, label=name)
        for xi, v in zip(x + (k - 0.5) * w, vals):
            ax1.text(xi, v + 0.12, f"{v:.1f}", ha="center", va="bottom", color=INK, fontsize=11, fontweight="bold")
    ax1.set_xticks(x, labels)
    ax1.set_ylabel("Số ngày tới chuyến đi chợ kế tiếp")
    ax1.set_title("A. Sau giỏ có đồ tươi, lần đi chợ kế tiếp đến muộn hơn", loc="left", fontsize=12)
    ax1.legend(loc="upper left")
    ax1.set_ylim(0, max(stats["mean"]) * 1.25)
    ax1.grid(axis="x", visible=False)

    edges = [-1, 3, 7, 14, 30, 180, 1e9]
    names = ["0–3", "4–7", "8–14", "15–30", "31–180", "chưa mua"]
    r = _rate_by_bins(X["days_since_last_perishable"], y, edges, names)
    ax2.bar(range(len(r)), r["mean"] * 100, width=0.62, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
    for i, (m, n) in enumerate(zip(r["mean"], r["size"])):
        ax2.text(i, m * 100 + 1.5, f"{m * 100:.0f}%", ha="center", va="bottom", color=INK, fontsize=11, fontweight="bold")
    ax2.axhline(y.mean() * 100, color=INK_2, linestyle="--", linewidth=1.2, zorder=2,
                label=f"Tỷ lệ chung {y.mean() * 100:.0f}%")
    ax2.legend(loc="upper right")
    ax2.set_xticks(range(len(r)), names)
    ax2.set_xlabel("Số ngày kể từ lần mua đồ tươi gần nhất (tại mốc chốt t₀)")
    ax2.set_ylabel(f"Tỷ lệ đi chợ trong {time_config.prediction_window_days} ngày tới (%)")
    ax2.set_title("B. Mua đồ tươi càng gần đây, càng dễ quay lại", loc="left", fontsize=12)
    ax2.set_ylim(0, 108)
    ax2.grid(axis="x", visible=False)
    fig.tight_layout()
    _save(fig, "05_perishable_trigger_effect.png")
    return stats, r


def fig12_urgency(X: pd.DataFrame, y: pd.Series):
    u = X["urgency_ratio"].clip(upper=5)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.9), gridspec_kw={"width_ratios": [1.15, 1]})
    ax1.hist(u, bins=np.linspace(0, 5, 41), color="#9fb7d8", edgecolor="white", linewidth=1, zorder=3)
    ax1.axvline(1.0, color=INK_2, linestyle="--", linewidth=1.2, zorder=4)
    ax1.text(1.05, ax1.get_ylim()[1] * 0.92, "đúng nhịp (= 1)", color=INK_2, fontsize=10)
    ax1.annotate("vắng ≥ 5 lần chu kỳ\n(gộp vào cột cuối)", xy=(4.95, np.sum(u >= 4.875)), xytext=(3.0, np.sum(u >= 4.875) * 0.9),
                 color=INK, fontsize=10, arrowprops={"arrowstyle": "-", "color": INK_2})
    ax1.set_xlabel("Urgency ratio = số ngày từ lần đi chợ cuối / chu kỳ trung vị của hộ")
    ax1.set_ylabel("Số lượt quan sát (hộ × mốc chốt)")
    ax1.set_title(f"A. Phân phối (trung vị = {X['urgency_ratio'].median():.2f})", loc="left", fontsize=12)
    ax1.grid(axis="x", visible=False)

    edges = [-0.01, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 1e12]
    names = ["≤0.5", "0.5–1", "1–1.5", "1.5–2", "2–3", "3–5", ">5"]
    r = _rate_by_bins(X["urgency_ratio"], y, edges, names)
    ax2.plot(range(len(r)), r["mean"] * 100, color=BLUE, marker="o", markersize=9, linewidth=2.2,
             markeredgecolor="white", markeredgewidth=1.5, zorder=3)
    for i, m in enumerate(r["mean"]):
        ax2.text(i, m * 100 + 3, f"{m * 100:.0f}%", ha="center", va="bottom", color=INK, fontsize=11, fontweight="bold")
    ax2.set_xticks(range(len(r)), names)
    ax2.set_xlabel("Urgency ratio")
    ax2.set_ylabel(f"Tỷ lệ đi chợ trong {time_config.prediction_window_days} ngày tới (%)")
    ax2.set_title("B. Càng trễ nhịp, càng ít quay lại", loc="left", fontsize=12)
    ax2.set_ylim(0, 108)
    fig.tight_layout()
    _save(fig, "12_urgency_ratio_distribution.png")
    return r


def fig07_campaign(baskets: pd.DataFrame, campaigns: pd.DataFrame):
    """(A) gap between shopping days inside vs outside the household's active campaigns;
    (B) trips per household, targeted vs never targeted (selection bias)."""
    days = baskets.drop_duplicates(["household_key", "DAY"])[["household_key", "DAY", "inter_shopping_day_gap"]]
    days = days.dropna(subset=["inter_shopping_day_gap"]).reset_index(drop=True)
    win = campaigns[["household_key", "START_DAY", "END_DAY"]]
    m = days.reset_index().merge(win, on="household_key", how="inner")
    inside_idx = m.loc[(m["DAY"] >= m["START_DAY"]) & (m["DAY"] <= m["END_DAY"]), "index"].unique()
    days["in_campaign"] = days.index.isin(inside_idx)
    gap = days.groupby("in_campaign")["inter_shopping_day_gap"].mean()

    trips = baskets.groupby("household_key")["BASKET_ID"].nunique()
    targeted = trips.index.isin(campaigns["household_key"].unique())
    tr = pd.Series({True: trips[targeted].mean(), False: trips[~targeted].mean()})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.9))
    for ax, vals, labels, fmt, title, ylabel in [
        (ax1, [gap[True], gap[False]], ["Trong thời gian\ncó chiến dịch", "Ngoài\nchiến dịch"], "{:.2f} ngày",
         "A. Khoảng cách TB giữa 2 ngày đi chợ", "Số ngày"),
        (ax2, [tr[True], tr[False]], [f"Hộ từng được nhắm\n({int(targeted.sum()):,} hộ)", f"Hộ chưa từng được nhắm\n({int((~targeted).sum()):,} hộ)"],
         "{:.0f} chuyến", "B. Nhưng hộ được nhắm vốn đã mua nhiều hơn", "Số giỏ hàng TB mỗi hộ (2 năm)"),
    ]:
        ax.bar([0, 1], vals, width=0.55, color=[BLUE, "#9fb7d8"], edgecolor="white", linewidth=2, zorder=3)
        for i, v in enumerate(vals):
            ax.text(i, v * 1.02, fmt.format(v), ha="center", va="bottom", color=INK, fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1], labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_ylim(0, max(vals) * 1.2)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    _save(fig, "07_campaign_acceleration.png")
    return gap, tr


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    _style()
    data = DataLoader.load_all()
    baskets = DataLoader.build_trip_level_baskets(data["transactions"], data["products"])
    ex = PointInTimeFeatureExtractor(baskets, lookback_days=time_config.observation_window_days)
    X, y, _ = build_dataset_for_cutoffs(ex, baskets, time_config.train_cutoffs)
    lift = fig03_weekday(baskets)
    stats, r_fresh = fig05_perishable(baskets, X, y)
    r_urg = fig12_urgency(X, y)
    camp = data["campaigns"].merge(data["campaign_desc"], on="CAMPAIGN", how="inner")
    gap, tr = fig07_campaign(baskets, camp)
    print("campaign gap (in/out):", gap.round(2).to_dict(), "| trips targeted/not:", tr.round(1).to_dict())
    print(f"weekday top-2 lift: {lift:.1%}")
    print("perishable next-gap:\n", stats.round(2))
    print("return rate by days since fresh purchase:\n", r_fresh.round(3))
    print("return rate by urgency:\n", r_urg.round(3))


if __name__ == "__main__":
    main()

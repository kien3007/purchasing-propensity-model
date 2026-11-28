"""
Simplified figures for the full presentation deck (non-technical audience).

One message per figure, plain-language titles and axes, no statistical jargon
(no CI, Δ, |SHAP|, log-odds, seed). The detailed technical versions stay in
src/reporting/model_figures.py (README, reports).

Reads the saved reports (model_performance_summary.json, backtest_folds.csv,
feature_ablation.csv, experiments/feature_selection.csv); only the "drivers"
figure recomputes SHAP values from the saved LightGBM model.

Usage:  python -m src.reporting.deck_figures
Output: docs/reports/figures/deck_*.png
"""
import json
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from src.config.settings import REPORTS_DIR, time_config
from src.reporting.model_figures import COLORS, FEATURE_VI, GRID, GROUP_VI, INK, INK_2, _save, _style
from src.features.production import SELECTED_FEATURES

logger = logging.getLogger(__name__)
BLUE, ORANGE, GREEN, GREY = COLORS["LightGBM"], COLORS["Logistic_Regression"], "#1baf7a", "#bdbcb8"
BIG = {"font.size": 15, "axes.titlesize": 17, "axes.labelsize": 15, "xtick.labelsize": 14, "ytick.labelsize": 14}


def _vn(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def _clean(ax, keep_left=False):
    for sp in ["top", "right"] + ([] if keep_left else ["left"]):
        ax.spines[sp].set_visible(False)


def split_timeline():
    H = time_config.prediction_window_days
    rows = [("Kiểm tra cuối", time_config.test_cutoffs, GREEN),
            ("Kiểm định", time_config.val_cutoffs, ORANGE),
            ("Học", time_config.train_cutoffs, BLUE)]
    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.axvspan(0, 200, color=GRID, alpha=0.6, zorder=0)
    ax.text(100, 1.5, "Ngày 1–200\nchỉ dùng làm\nlịch sử", ha="center", va="center", color=INK_2, fontsize=14)
    for r, (name, cuts, color) in enumerate(rows):
        for t0 in cuts:
            ax.add_patch(Rectangle((t0, r + 0.1), H, 0.45, facecolor=color, edgecolor="white", linewidth=1.5))
        ax.text(212, r + 0.78, f"{name}: {len(cuts)} cutoff, ngày {cuts[0]}–{cuts[-1]}",
                ha="left", va="center", fontsize=15, color=INK)
    ax.set_xlim(0, 715)
    ax.set_ylim(-0.05, 3.05)
    ax.set_yticks([])
    ax.set_xticks([1, 200, 508, 606, 711], ["Ngày 1", "200", "508", "606", "711 (hết dữ liệu)"])
    ax.set_xlabel(f"Mỗi ô = {H} ngày sau một cutoff, dùng làm đáp án (có mua hay không)")
    ax.grid(False)
    _clean(ax)
    ax.set_title("Chia dữ liệu theo thời gian: học trên quá khứ, kiểm tra trên tương lai", loc="left")
    fig.tight_layout()
    _save(fig, "deck_split_timeline.png")


def feature_groups(n=10):
    """Leave one group out: how much the score falls when each group is removed from the full pool."""
    res = pd.read_csv(REPORTS_DIR / "feature_ablation.csv")
    full = res.iloc[0]
    sub = res.iloc[1:].copy()
    sub["label"] = [GROUP_VI.get(g, g) for g in sub["group"]]
    sub["loss"] = sub["lgb_val_drop"] * 1000  # in thousandths of ROC-AUC
    n_rest = len(sub) - n
    sub = sub.sort_values("loss").tail(n)
    noise = 2 * full["lgb_val_auc_std"] * 1000
    needed = sub["loss"] > noise
    fig, ax = plt.subplots(figsize=(13.5, 5.4))
    ax.axvspan(-noise, noise, color=GRID, alpha=0.9, zorder=0)
    ax.barh(sub["label"], sub["loss"], color=[BLUE if h else GREY for h in needed], height=0.65, zorder=3)
    for i, (g, h) in enumerate(zip(sub["loss"], needed)):
        if h:
            ax.text(g + 0.015, i, f"−{_vn(g)}", va="center", fontsize=14, color=INK, fontweight="bold")
    ax.axvline(0, color=INK_2, linewidth=1)
    ax.set_xlabel("Điểm xếp hạng mất đi khi bỏ nhóm khỏi bộ đầy đủ (phần nghìn ROC-AUC)\n"
                  "Vùng xám = chênh lệch ngẫu nhiên, không có ý nghĩa.\n"
                  f"{n_rest} nhóm còn lại đều nằm trong vùng xám: bỏ đi thì nhóm khác bù được.",
                  fontsize=13)
    ax.grid(axis="y", visible=False)
    _clean(ax)
    ax.set_title("Bỏ từng nhóm đặc điểm: nhóm nào không thể thay thế? (xanh: mất điểm rõ)", loc="left")
    fig.tight_layout()
    _save(fig, "deck_feature_groups.png")


def feature_count():
    sel = pd.read_csv(REPORTS_DIR / "experiments" / "feature_selection.csv")
    curve = sel[sel["stage"].str.startswith(("1.", "3."))].sort_values("n_features")  # top-k + the filtered set
    chosen = sel[sel["n_features"] == len(SELECTED_FEATURES)].iloc[-1]
    fig, ax = plt.subplots(figsize=(12, 5.6))
    pos = np.arange(len(curve))  # evenly spaced (k values are uneven)
    ax.plot(pos, curve["val_roc_auc"], color=BLUE, marker="o", markersize=10, linewidth=3,
            markeredgecolor="white", markeredgewidth=1.5)
    K = len(SELECTED_FEATURES)
    xs = np.interp(chosen["n_features"], curve["n_features"], pos)
    ax.scatter([xs], [chosen["val_roc_auc"]], s=420, marker="*", color=ORANGE, zorder=5, edgecolor="white", linewidth=1.2)
    ax.annotate(f"Chọn {K} đặc điểm", (xs, chosen["val_roc_auc"]), xytext=(0, 16),
                textcoords="offset points", ha="center", fontsize=15, fontweight="bold", color=INK)
    lo, hi = curve["val_roc_auc"].min(), max(curve["val_roc_auc"].max(), chosen["val_roc_auc"])
    ax.set_ylim(lo - (hi - lo) * 0.08, hi + (hi - lo) * 0.25)
    ax.set_xticks(pos, [str(n) for n in curve["n_features"]])
    ax.set_xlabel("Số đặc điểm giữ lại (giữ những đặc điểm quan trọng nhất trước)\n"
                  "Ngôi sao: bộ được chọn, nhỏ nhất mà điểm vẫn ngang bộ tốt nhất")
    ax.set_ylabel("Điểm xếp hạng (ROC-AUC)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: _vn(v, 4)))
    _clean(ax, keep_left=True)
    ax.set_title("Điểm xếp hạng theo số đặc điểm giữ lại", loc="left")
    fig.tight_layout()
    _save(fig, "deck_feature_count.png")


def selection_funnel():
    """How many features survive each selection step, with the validation score after the step."""
    # Production uses the statistical filter only (src/features/production.py): pool -> a. near-constant -> b. near-duplicates
    f = pd.read_csv(REPORTS_DIR / "experiments" / "feature_selection_funnel.csv")
    st = pd.read_csv(REPORTS_DIR / "experiments" / "feature_selection_stages.csv", index_col=0)
    n_pool, n_kept = int(f["n_features"].iloc[0]), len(SELECTED_FEATURES)
    n_const = int(st["stage1"].str.startswith("near-constant").sum())
    names = ["Tạo ra", "a. Bỏ đặc điểm\ngần như không đổi", "b. Bỏ đặc điểm\ngần trùng nhau"]
    n = [n_pool, n_pool - n_const, n_kept]
    auc = [f["val_roc_auc"].iloc[0], None, f["val_roc_auc"].iloc[1]]
    fig, ax = plt.subplots(figsize=(12.5, 5.4))
    x = np.arange(len(n))
    ax.bar(x, n, width=0.6, color=[GREY, GREY, BLUE], zorder=3)
    for i, (k, v) in enumerate(zip(n, auc)):
        ax.text(i, k + max(n) * 0.02, f"{k} đặc điểm", ha="center", fontsize=16, fontweight="bold", color=INK)
        if v is not None:
            ax.text(i, k / 2, f"ROC-AUC\n{_vn(v, 4)}", ha="center", va="center", fontsize=13, color="white",
                    fontweight="bold")
    ax.set_xticks(x, names)
    ax.set_ylim(0, max(n) * 1.15)
    ax.set_yticks([])
    ax.grid(False)
    _clean(ax)
    ax.set_title("Số đặc điểm còn lại sau mỗi bước lọc (điểm đo trên giai đoạn kiểm định)", loc="left")
    fig.tight_layout()
    _save(fig, "deck_selection_funnel.png")


def model_compare(perf):
    # baseline ladder, simplest at the top
    models = [("Đoán cùng một tỷ lệ cho mọi hộ", "Base_Rate", GREY),
              ("Lặp lại tuần trước", "Persistence_7d", GREY),
              ("Quy tắc đúng nhịp", "Heuristic_Rule", GREY),
              ("Tra bảng số chuyến 60 ngày", "Frequency_Rate_60d", GREEN),
              ("Hồi quy Logistic", "Logistic_Regression", ORANGE),
              ("LightGBM", "LightGBM", BLUE)]
    vals = [perf[k]["roc_auc"] for _, k, _ in models]
    fig, ax = plt.subplots(figsize=(12, 5.8))
    y = np.arange(len(models))
    ax.barh(y, [v - 0.5 for v in vals], left=0.5, color=[c for *_, c in models], height=0.6, zorder=3)
    for i, v in enumerate(vals):
        ax.text(v + 0.004, i, _vn(v, 3), va="center", fontsize=16, fontweight="bold", color=INK)
    ax.set_yticks(y, [m for m, _, _ in models])
    ax.invert_yaxis()
    ax.set_xlim(0.5, 0.92)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9], ["0,5\n(đoán mò)", "0,6", "0,7", "0,8", "0,9"])
    ax.set_xlabel("Điểm xếp hạng ROC-AUC trên giai đoạn kiểm tra (1,0 = hoàn hảo)")
    ax.grid(axis="y", visible=False)
    _clean(ax)
    ax.set_title("Điểm xếp hạng của 6 cách dự đoán, từ đơn giản đến phức tạp", loc="left")
    fig.tight_layout()
    _save(fig, "deck_model_compare.png")


def calibration(perf):
    dec = pd.DataFrame(perf["LightGBM"]["decile_table"])
    x, y = dec["avg_predicted_prob"] * 100, dec["actual_response_rate"] * 100
    fig, ax = plt.subplots(figsize=(12.5, 5.6))
    ax.plot([0, 100], [0, 100], color=INK_2, linestyle="--", linewidth=1.5, label="Dự đoán khớp hoàn toàn với thực tế")
    ax.plot(x, y, color=BLUE, marker="o", markersize=11, linewidth=3, markeredgecolor="white", markeredgewidth=1.5,
            label="LightGBM, mỗi chấm = 1 nhóm 10% khách")
    ax.set_xlim(0, 102)
    ax.set_ylim(0, 102)
    ax.set_xlabel("Mô hình dự đoán khả năng mua (%)")
    ax.set_ylabel("Tỷ lệ hộ thật sự mua (%)")
    ax.legend(loc="upper left", fontsize=13.5)
    _clean(ax, keep_left=True)
    ax.set_title("Xác suất dự đoán so với thực tế", loc="left")
    fig.tight_layout()
    _save(fig, "deck_calibration.png")


def backtest():
    folds = pd.read_csv(REPORTS_DIR / "backtest_folds.csv")
    auc = folds.pivot(index="test_cutoff", columns="model", values="roc_auc")
    lines = [("LightGBM", "LightGBM", BLUE), ("Logistic", "Logistic_Regression", ORANGE),
             ("Chỉ dùng số lần đi chợ 60 ngày", "Frequency_Rate_60d", GREEN)]
    fig, ax = plt.subplots(figsize=(12.5, 5.6))
    x = np.arange(len(auc))
    # end labels: keep them at least `gap` apart so close lines do not overprint each other
    ends = sorted(((auc[key].iloc[-1], i) for i, (_, key, _) in enumerate(lines)), reverse=True)
    lo, hi = min(auc[k].min() for _, k, _ in lines), max(auc[k].max() for _, k, _ in lines)
    gap = (hi - lo) * 0.075
    ypos, prev = {}, None
    for y, i in ends:
        y = y if prev is None else min(y, prev - gap)
        ypos[i], prev = y, y
    for i, (name, key, color) in enumerate(lines):
        ax.plot(x, auc[key], color=color, marker="o", markersize=9, linewidth=3, markeredgecolor="white",
                markeredgewidth=1.5)
        ax.text(x[-1] + 0.12, ypos[i], f"{name} (TB {_vn(auc[key].mean(), 3)})", va="center",
                fontsize=14, color=color, fontweight="bold")
    ax.set_xticks(x, [f"ngày {t}" for t in auc.index])
    ax.set_xlim(-0.3, len(x) + 2.6)
    ax.set_ylabel("Điểm xếp hạng (ROC-AUC)")
    ax.set_xlabel("Thời điểm kiểm tra (mỗi lần học lại từ đầu, chỉ dùng dữ liệu trước thời điểm đó)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: _vn(v, 2)))
    _clean(ax, keep_left=True)
    ax.set_title("Điểm xếp hạng qua 7 lần kiểm tra ở các thời điểm khác nhau", loc="left")
    fig.tight_layout()
    _save(fig, "deck_backtest.png")


def drivers(n=8):
    from src.data.loader import DataLoader
    from src.features.production import SELECTED_FEATURES, make_extractor
    from src.models.trainer import LightGBMPropensityModel
    from src.pipelines.train_pipeline import build_dataset_for_cutoffs
    raw = DataLoader.load_all()
    baskets = DataLoader.build_trip_level_baskets(raw["transactions"], raw["products"])
    Xte, _, _ = build_dataset_for_cutoffs(make_extractor(raw, baskets), baskets, time_config.test_cutoffs)
    lgb = LightGBMPropensityModel.load()
    sv, _ = lgb.explain(Xte.iloc[:1000])
    s = pd.Series(np.abs(sv).mean(axis=0), index=list(SELECTED_FEATURES)).sort_values(ascending=False).head(n)
    s = s / s.iloc[0] * 100  # relative to the strongest factor
    fig, ax = plt.subplots(figsize=(13.5, 5.4))
    labels = [FEATURE_VI.get(f, f) for f in s.index][::-1]
    vals = s.to_numpy()[::-1]
    ax.barh(labels, vals, color=[BLUE] * (n - 3) + [BLUE] * 3, height=0.62, zorder=3)
    for i, v in enumerate(vals):
        ax.text(v + 1, i, f"{v:.0f}", va="center", fontsize=14, color=INK)
    ax.set_xlim(0, 112)
    ax.set_xlabel("Mức ảnh hưởng đến dự đoán (yếu tố mạnh nhất = 100)")
    ax.grid(axis="y", visible=False)
    _clean(ax)
    ax.set_title("Các yếu tố ảnh hưởng nhiều nhất đến khả năng quay lại", loc="left")
    fig.tight_layout()
    _save(fig, "deck_drivers.png")


def deciles(perf):
    dec = pd.DataFrame(perf["LightGBM"]["decile_table"])
    rates = dec["actual_response_rate"].to_numpy() * 100
    base = perf["LightGBM"]["base_rate"] * 100
    fig, ax = plt.subplots(figsize=(12.5, 5.4))
    x = np.arange(10)
    ax.bar(x, rates, width=0.65, color=BLUE, zorder=3)
    ax.axhline(base, color=INK_2, linestyle="--", linewidth=1.5, zorder=4)
    ax.text(9.5, base + 2, f"trung bình {_vn(base)}%", ha="right", va="bottom", fontsize=13.5, color=INK_2)
    for xi, r in zip(x, rates):
        ax.text(xi, r + 1.5, f"{_vn(r, 1)}%", ha="center", va="bottom", fontsize=14, fontweight="bold", color=INK)
    ax.set_xticks(x, [f"{i + 1}" for i in range(10)])
    ax.set_ylim(0, 112)
    ax.set_xlabel("Nhóm khách theo điểm dự đoán (1 = điểm cao nhất, mỗi nhóm 10% khách)")
    ax.set_ylabel("Tỷ lệ hộ thật sự mua (%)")
    ax.grid(axis="x", visible=False)
    _clean(ax, keep_left=True)
    ax.set_title("Tỷ lệ mua thực tế của 10 nhóm khách", loc="left")
    fig.tight_layout()
    _save(fig, "deck_deciles.png")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    _style()
    perf = json.loads((REPORTS_DIR / "model_performance_summary.json").read_text(encoding="utf-8"))
    with plt.rc_context(BIG):
        split_timeline()
        feature_groups()
        feature_count()
        selection_funnel()
        model_compare(perf)
        calibration(perf)
        backtest()
        deciles(perf)
        drivers()


if __name__ == "__main__":
    main()

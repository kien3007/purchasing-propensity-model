"""
Simplified figures for the full presentation deck (non-technical audience).

One message per figure, plain-language titles and axes, no statistical jargon
(no CI, Δ, |SHAP|, log-odds, seed). The detailed technical versions stay in
src/reporting/model_figures.py (README, reports).

Reads the saved reports (model_performance_summary.json, backtest_folds.csv,
experiments/feature_selection.csv); only the SHAP beeswarm
recomputes SHAP values from the saved LightGBM model.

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
from src.reporting.model_figures import COLORS, FEATURE_VI, GRID, INK, INK_2, _save, _style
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


def _counts_and_labels(baskets, cutoffs, window=60):
    """baskets_count_60d (as in the feature builder: distinct baskets in (t0 - 60, t0]) and the 7-day label."""
    from src.features.time_windows import generate_point_in_time_labels
    parts = []
    for t0 in cutoffs:
        w = baskets[(baskets["DAY"] > t0 - window) & (baskets["DAY"] <= t0)]
        lab = generate_point_in_time_labels(baskets, t0)[["household_key", "target"]]
        cnt = w.groupby("household_key")["BASKET_ID"].nunique().rename("baskets_count_60d")
        parts.append(lab.merge(cnt, on="household_key", how="left").fillna({"baskets_count_60d": 0}))
    return pd.concat(parts, ignore_index=True)


def lookup_table():
    """The frequency-rate lookup baseline: purchase rate by trips in the last 60 days, learned on the train cutoffs."""
    from sklearn.metrics import roc_auc_score

    from src.data.loader import DataLoader
    from src.models.baselines import FrequencyRateBaseline
    raw = DataLoader.load_all()
    baskets = DataLoader.build_trip_level_baskets(raw["transactions"], raw["products"])
    tr = _counts_and_labels(baskets, time_config.train_cutoffs)
    va = _counts_and_labels(baskets, time_config.val_cutoffs)
    rule = FrequencyRateBaseline().fit(tr, tr["target"])
    val_auc = roc_auc_score(va["target"], rule.predict_proba(va)[:, 1])
    logger.info(f"Lookup table: validation ROC-AUC {val_auc:.4f}")
    k = tr["baskets_count_60d"].clip(upper=rule.cap)
    table = tr.groupby(k)["target"].agg(["mean", "size"])
    base = tr["target"].mean() * 100

    fig, ax = plt.subplots(figsize=(12.5, 5.6))
    ax.axhline(base, color=INK_2, linestyle="--", linewidth=1.5, zorder=2)
    ax.text(rule.cap + 0.5, base + 2, f"Đoán cùng một tỷ lệ cho mọi hộ: {_vn(base)}%", ha="right", va="bottom",
            fontsize=13.5, color=INK_2)
    ax.plot(table.index, table["mean"] * 100, color=GREEN, marker="o", markersize=7, linewidth=2.5,
            markeredgecolor="white", markeredgewidth=1, zorder=3)
    ax.set_xlim(-0.8, rule.cap + 0.8)
    ax.set_ylim(0, 105)
    ax.set_xticks([0, 5, 10, 15, 20, 25, 30, 35, 40], ["0", "5", "10", "15", "20", "25", "30", "35", "≥40"])
    ax.set_xlabel("Số chuyến trong 60 ngày trước cutoff (baskets_count_60d)")
    ax.set_ylabel("Tỷ lệ hộ mua trong 7 ngày tới (%)")
    _clean(ax, keep_left=True)
    ax.set_title("Bảng tra học trên tập huấn luyện (train): mỗi số chuyến ứng với một tỷ lệ mua", loc="left")
    fig.tight_layout()
    _save(fig, "deck_lookup_table.png")
    return val_auc


def model_compare(perf):
    """Test-period comparison on ROC-AUC and top-decile lift."""
    models = [("Baseline", "Frequency_Rate_60d", GREEN),
              ("Hồi quy Logistic", "Logistic_Regression", ORANGE),
              ("LightGBM", "LightGBM", BLUE)]
    panels = [("ROC-AUC", "roc_auc", 1, 3, (0.5, 0.92), (0.5, 0.6, 0.7, 0.8, 0.9)),
              ("Lift 10% điểm cao nhất", "top_decile_lift", 1, 2, (1.0, 2.1),
               (1.0, 1.25, 1.5, 1.75))]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True, gridspec_kw={"wspace": 0.08})
    y = np.arange(len(models))
    for ax, (title, key, scale, dec, xlim, ticks) in zip(axes, panels):
        vals = [perf[k][key] * scale for _, k, _ in models]
        ax.barh(y, [v - xlim[0] for v in vals], left=xlim[0], color=[c for *_, c in models], height=0.55, zorder=3)
        for i, v in enumerate(vals):
            ax.text(v + (xlim[1] - xlim[0]) * 0.015, i, _vn(v, dec), va="center", fontsize=15, fontweight="bold",
                    color=INK)
        ax.set_xlim(*xlim)
        ax.set_xticks(ticks, [_vn(v, 2 if key == "top_decile_lift" else (1 if key == "ece" else 1)) for v in ticks])
        ax.set_ylim(len(models) - 0.4, -0.6)
        ax.set_title(title, loc="left", fontsize=14, pad=14)
        ax.grid(axis="y", visible=False)
        _clean(ax)
    axes[0].set_yticks(y, [m for m, _, _ in models])
    fig.tight_layout()
    _save(fig, "deck_model_compare.png")


def calibration(perf):
    """Xác suất dự đoán so với tỷ lệ mua thật, 10 nhóm điểm trên tập kiểm tra (đã lưu), mỗi mô hình một ô."""
    models = [("Frequency_Rate_60d", "Baseline", GREEN), ("Logistic_Regression", "Logistic Regression", ORANGE),
              ("LightGBM", "LightGBM", BLUE)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), sharex=True, sharey=True, gridspec_kw={"wspace": 0.1})
    for ax, (key, label, color) in zip(axes, models):
        dec = pd.DataFrame(perf[key]["decile_table"])
        ax.plot([0, 100], [0, 100], color=INK_2, linestyle="--", linewidth=1.5)
        ax.plot(dec["avg_predicted_prob"] * 100, dec["actual_response_rate"] * 100, color=color, linewidth=3,
                marker="o", markersize=8, markeredgecolor="white", markeredgewidth=1.2)
        ax.set_xlim(0, 102)
        ax.set_ylim(0, 102)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_title(label, loc="left", color=color, fontsize=16)
        _clean(ax, keep_left=True)
    axes[0].text(3, 92, "Nét đứt: dự đoán khớp\nhoàn toàn với thực tế", ha="left", va="top", fontsize=12.5, color=INK_2)
    axes[0].set_ylabel("Tỷ lệ hộ thật sự mua (%)")
    axes[1].set_xlabel("Mô hình dự đoán khả năng mua (%)")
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
        ax.text(x[-1] + 0.12, ypos[i], f"{name} (TB {_vn(auc[key].mean(), 4)})", va="center",
                fontsize=14, color=color, fontweight="bold")
    ax.set_xticks(x, [f"ngày {t}" for t in auc.index])
    ax.set_xlim(-0.3, len(x) + 2.6)
    ax.set_ylabel("Điểm xếp hạng (ROC-AUC)")
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.01))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: _vn(v, 2)))
    _clean(ax, keep_left=True)
    ax.set_title(f"Điểm xếp hạng qua {len(auc)} lần kiểm tra ở các thời điểm khác nhau", loc="left")
    fig.tight_layout()
    _save(fig, "deck_backtest.png")


def _ordinal(col: pd.Series) -> pd.Series:
    """Colour value for a categorical column: the number in its level ("Level7" -> 7); UNKNOWN -> NaN (grey)."""
    if not isinstance(col.dtype, pd.CategoricalDtype) and col.dtype != object:
        return col.astype(float)
    return pd.to_numeric(col.astype(str).str.extract(r"(\d+)$")[0], errors="coerce")


def shap_beeswarm(n=20, n_rows=3000, seed=42):
    """SHAP summary (beeswarm) of the saved LightGBM on a random sample of the test rows (all 16 cutoffs)."""
    import shap

    from src.data.loader import DataLoader
    from src.features.production import make_extractor
    from src.models.trainer import LightGBMPropensityModel
    from src.pipelines.train_pipeline import build_dataset_for_cutoffs
    raw = DataLoader.load_all()
    baskets = DataLoader.build_trip_level_baskets(raw["transactions"], raw["products"])
    Xte, _, _ = build_dataset_for_cutoffs(make_extractor(raw, baskets), baskets, time_config.test_cutoffs)
    X = Xte[list(SELECTED_FEATURES)].sample(n_rows, random_state=seed)
    sv, _ = LightGBMPropensityModel.load().explain(X)
    X_colour = X.apply(_ordinal)

    shap.summary_plot(sv, X_colour, feature_names=list(X.columns),
                      max_display=n, show=False, plot_size=(16, 7.4), alpha=0.6,
                      color_bar_label="Giá trị đặc trưng")
    fig = plt.gcf()
    ax, cbar = fig.axes[0], fig.axes[-1]
    cbar.set_yticks(cbar.get_ylim(), ["Thấp", "Cao"], fontsize=14)
    cbar.set_ylabel("Giá trị đặc trưng", fontsize=14, labelpad=-8)
    ax.tick_params(axis="y", labelsize=15)
    ax.tick_params(axis="x", labelsize=13.5)
    ax.set_xlabel("Tác động lên dự đoán (SHAP, log-odds): bên phải = khả năng quay lại cao hơn\n"
                  "Chấm xám: không có giá trị (ví dụ hộ không khai báo thu nhập)", fontsize=14)
    fig.suptitle("Mỗi chấm là một hộ tại một cutoff: màu là giá trị đặc trưng, vị trí là tác động lên dự đoán",
                 x=0.01, ha="left", fontsize=17, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, "deck_shap_beeswarm.png")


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
        lookup_table()
        model_compare(perf)
        calibration(perf)
        backtest()
        deciles(perf)
        shap_beeswarm()


if __name__ == "__main__":
    main()

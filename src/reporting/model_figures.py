"""
Model-evaluation figures for the presentation deck (figures 13-18, 33, 34).

Rebuilds the OOT test predictions of the three benchmark models from the saved
LightGBM artifact plus freshly fitted baselines (same code path as
src/pipelines/train_pipeline.py), and reads the backtest / ablation CSVs.

Usage (after train_pipeline, backtest and feature_ablation have run):
    python -m src.reporting.model_figures
"""
import json
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from src.config.settings import REPORTS_DIR, time_config
from src.data.loader import DataLoader
from src.evaluation.metrics import compute_decile_lift
from src.models.baselines import HeuristicRecencyBaseline, LogisticRegressionBaseline
from src.models.trainer import LightGBMPropensityModel
from src.pipelines.train_pipeline import build_dataset_for_cutoffs

logger = logging.getLogger(__name__)
FIG_DIR = REPORTS_DIR / "figures"

# Fixed identity colors (validated categorical slots 1-3; heuristic = neutral context gray)
COLORS = {
    "LightGBM": "#2a78d6",
    "Logistic_Regression": "#eb6834",
    "Frequency_Rate_60d": "#1baf7a",
    "Heuristic_Rule": "#8a8986",
    "Persistence_7d": "#b5b4b0",
    "Base_Rate": "#d6d5d1",
}
LABELS = {
    "LightGBM": "LightGBM",
    "Logistic_Regression": "Logistic Regression",
    "Frequency_Rate_60d": "Quy tắc tần suất (60 ngày)",
    "Heuristic_Rule": "Heuristic đúng nhịp",
    "Persistence_7d": "Lặp lại tuần trước",
    "Base_Rate": "Tỷ lệ chung (không kỹ năng)",
}
MARKERS = {"LightGBM": "o", "Logistic_Regression": "s", "Frequency_Rate_60d": "D", "Heuristic_Rule": "^",
           "Persistence_7d": "v", "Base_Rate": "x"}
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

from src.features.production import FEATURE_VI as _FEATURE_VI, SELECTED_FEATURES, make_extractor  # noqa: E402

FEATURE_VI = dict(_FEATURE_VI)
GROUP_VI = {
    "base_recency_cycle": "Lần ghé gần nhất và nhịp quen",
    "base_frequency": "Số chuyến 14–180 ngày",
    "base_spend_basket": "Chi tiêu và giỏ hàng cơ bản",
    "base_marketing": "Chiến dịch và coupon cơ bản",
    "base_store": "Mức gắn bó cửa hàng chính",
    "demographics": "Nhân khẩu học",
    "category_breadth": "Độ rộng ngành hàng",
    "gas_trips": "Giỏ chỉ đổ xăng",
    "regularity": "Nhịp đều đặn (CV)",
    "basket_mix": "Nhãn riêng / đồ tươi",
    "coupon_campaign": "Coupon & chiến dịch",
    "causal_store": "Trưng bày / tờ rơi",
    "personal_survival": "Xác suất quay lại cá nhân",
    "hit_rate_history": "Tỷ lệ trúng trong quá khứ",
    "activity_consistency": "Độ đều đặn hoạt động",
    "tenure": "Thâm niên khách hàng",
    "spend_trend": "Xu hướng chi tiêu",
    "calendar": "Ngày lễ trong cửa sổ",
    "category_recency": "Lần mua cuối theo ngành hàng",
    "category_spend_share": "Tỷ trọng chi tiêu theo ngành",
    "gap_dynamics": "Khoảng cách giữa các chuyến",
    "multi_window_trends": "Xu hướng nhiều cửa sổ",
    "basket_structure": "Cấu trúc giỏ hàng",
    "shopping_time": "Giờ đi chợ",
    "store_network": "Mạng lưới cửa hàng",
    "campaign_history": "Lịch sử chiến dịch",
    "window_frequency": "Tần suất nhiều cửa sổ",
    "weekly_activity": "Hoạt động theo tuần",
    "hit_rate_more": "Tỷ lệ trúng nhiều cửa sổ",
    "decayed_activity": "Hoạt động có trọng số gần đây",
    "trend_slopes": "Xu hướng theo tuần",
    "window_ratios": "Tỷ số giữa các cửa sổ",
    "gap_distribution": "Phân phối khoảng cách",
    "elapsed_vs_cycle": "Số ngày vắng so với nhịp quen",
    "weekday_pattern": "Ngày quen trong tuần",
    "basket_more": "Giỏ hàng gần nhất và dài hạn",
    "category_activity": "Số ngày mua theo nhóm hàng",
    "dept_breadth_more": "Độ rộng ngành hàng (thêm cửa sổ)",
    "price_promo": "Giảm giá, coupon, xăng",
    "campaign_more": "Loại chiến dịch đang nhận",
    "store_more": "Cửa hàng khác và cửa hàng mới",
    "time_more": "Giờ đi chợ dài hạn",
    "tenure_more": "Chi tiêu trọn đời",
}


def _style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titleweight": "bold",
        "axes.titlesize": 13,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "legend.frameon": False,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "figure.facecolor": "white",
    })


def _save(fig, name):
    path = FIG_DIR / name
    fig.savefig(path)
    plt.close(fig)
    logger.info(f"Saved {path}")


def _test_predictions():
    raw = DataLoader.load_all()
    baskets = DataLoader.build_trip_level_baskets(raw["transactions"], raw["products"])
    ex = make_extractor(raw, baskets)
    Xtr, ytr, _ = build_dataset_for_cutoffs(ex, baskets, time_config.train_cutoffs)
    Xte, yte, _ = build_dataset_for_cutoffs(ex, baskets, time_config.test_cutoffs)
    cols = list(SELECTED_FEATURES)
    lgb = LightGBMPropensityModel.load()
    probs = {
        "LightGBM": lgb.predict_proba(Xte)[:, 1],
        "Logistic_Regression": LogisticRegressionBaseline().fit(Xtr[cols], ytr).predict_proba(Xte[cols])[:, 1],
        "Heuristic_Rule": HeuristicRecencyBaseline().fit(Xtr, ytr).predict_proba(Xte)[:, 1],
    }
    return yte.to_numpy(), probs, lgb, Xte, cols


def fig13_reliability(y, probs, perf):
    fig, ax = plt.subplots(figsize=(6.8, 6.2))
    ax.plot([0, 1], [0, 1], color=INK_2, linestyle="--", linewidth=1.2, label="Khớp hoàn hảo")
    for key in ["LightGBM", "Logistic_Regression"]:
        dec = compute_decile_lift(y, probs[key])
        ax.plot(dec["avg_predicted_prob"], dec["actual_response_rate"], color=COLORS[key], marker=MARKERS[key],
                markersize=8, linewidth=2, markeredgecolor="white", markeredgewidth=1.5,
                label=f"{LABELS[key]} (ECE = {perf[key]['ece']*100:.1f}%)")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Xác suất dự báo trung bình của decile")
    ax.set_ylabel("Tỷ lệ mua thực tế của decile")
    ax.set_title("Độ tin cậy xác suất (mỗi điểm = 1 decile)", loc="left")
    ax.legend(loc="upper left")
    _save(fig, "13_reliability_calibration_curve.png")


def fig14_benchmark(y, probs, perf):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5), gridspec_kw={"width_ratios": [1, 1.1]})
    order = ["LightGBM", "Logistic_Regression", "Heuristic_Rule"]
    ax1.plot([0, 1], [0, 1], color=GRID, linewidth=1.2, linestyle="--")
    for key in order:
        fpr, tpr, _ = roc_curve(y, probs[key])
        ax1.plot(fpr, tpr, color=COLORS[key], linewidth=2,
                 label=f"{LABELS[key]} (AUC {perf[key]['roc_auc']:.3f})")
    ax1.set_xlabel("Tỷ lệ dương tính giả (FPR)")
    ax1.set_ylabel("Tỷ lệ dương tính thật (TPR)")
    ax1.set_title("A. Đường cong ROC trên tập OOT Test", loc="left")
    ax1.legend(loc="lower right")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1.01)

    # B. ROC-AUC with 95% bootstrap CI (zoomed to the two ML models + heuristic note)
    ml = ["LightGBM", "Logistic_Regression"]
    for i, key in enumerate(ml):
        est, (lo, hi) = perf[key]["roc_auc"], perf[key]["roc_auc_ci"]
        ax2.errorbar(est, i, xerr=[[est - lo], [hi - est]], fmt=MARKERS[key], color=COLORS[key],
                     markersize=10, capsize=6, elinewidth=2, markeredgecolor="white", markeredgewidth=1.5)
        ax2.text(hi + 0.0015, i, f"{est:.4f}  [{lo:.3f}; {hi:.3f}]", va="center", color=INK, fontsize=11)
    t = perf["statistical_tests"]["LightGBM_vs_Logistic_Regression__roc_auc"]
    ax2.set_yticks(range(len(ml)), [LABELS[k] for k in ml])
    ax2.set_ylim(-0.8, 2.0)
    ax2.invert_yaxis()
    ax2.set_xlim(0.838, 0.892)
    ax2.set_xlabel("ROC-AUC (khoảng tin cậy 95%, 1.000 lần bootstrap)")
    ax2.set_title("B. Khoảng tin cậy & kiểm định ghép cặp", loc="left")
    ax2.text(0.840, 1.75,
             f"Ghép cặp LightGBM − Logistic: Δ = {t['diff']:+.4f}  [{t['ci_low']:+.4f}; {t['ci_high']:+.4f}]\n"
             f"→ khoảng tin cậy của chênh lệch nằm hoàn toàn trên 0",
             color=INK, fontsize=10.5, va="center")
    ax2.grid(axis="y", visible=False)
    fig.tight_layout()
    _save(fig, "14_model_benchmark_roc_pr.png")


def fig15_decile(y, probs, perf):
    dec = compute_decile_lift(y, probs["LightGBM"])
    rates = dec["actual_response_rate"].to_numpy() * 100
    base = perf["LightGBM"]["base_rate"] * 100
    fig, ax = plt.subplots(figsize=(11, 4.8))
    x = np.arange(10)
    ax.bar(x, rates, width=0.62, color=COLORS["LightGBM"], edgecolor="white", linewidth=2, zorder=3)
    ax.axhline(base, color=INK_2, linestyle="--", linewidth=1.3, zorder=4)
    ax.text(9.45, base + 1.5, f"Tỷ lệ cơ sở {base:.1f}%", ha="right", va="bottom", color=INK_2, fontsize=10.5)
    for xi, r in zip(x, rates):
        ax.text(xi, r + 1.2, f"{r:.1f}%", ha="center", va="bottom", color=INK, fontsize=10.5, fontweight="bold")
    ax.set_xticks(x, [f"D{i+1}" for i in range(10)])
    ax.set_ylim(0, 108)
    ax.set_ylabel(f"Tỷ lệ mua thực tế trong {time_config.prediction_window_days} ngày (%)")
    ax.set_xlabel(f"Decile xác suất dự báo (D1 = cao nhất), mỗi decile {len(y) // 10:,} lượt quan sát".replace(",", "."))
    ax.grid(axis="x", visible=False)
    _save(fig, "15_decile_lift_chart.png")


def fig16_gains(y, probs):
    fig, ax = plt.subplots(figsize=(7.5, 6))
    pct = np.arange(0, 101, 10)
    ax.plot([0, 100], [0, 100], color=INK_2, linestyle="--", linewidth=1.2, label="Gửi ngẫu nhiên")
    # LightGBM drawn last so it stays visible: the two curves nearly coincide
    for key in ["Logistic_Regression", "LightGBM"]:
        dec = compute_decile_lift(y, probs[key])
        gains = np.concatenate([[0], dec["cum_gains_pct"].to_numpy()])
        ax.plot(pct, gains, color=COLORS[key], marker=MARKERS[key], markersize=7, linewidth=2,
                markeredgecolor="white", markeredgewidth=1.2, label=LABELS[key])
    lgb30 = compute_decile_lift(y, probs["LightGBM"])["cum_gains_pct"].iloc[2]
    ax.annotate(f"Top 30% → {lgb30:.1f}% người mua", xy=(30, lgb30), xytext=(42, 30),
                color=INK, fontsize=10.5, arrowprops={"arrowstyle": "-", "color": INK_2})
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 102)
    ax.set_xlabel("% lượt quan sát được tiếp cận (xếp theo xác suất)")
    ax.set_ylabel("% tổng số người mua thu được")
    ax.legend(loc="lower right")
    _save(fig, "16_cumulative_gains_curve.png")


def _hbar(series: pd.Series, xlabel: str, fmt, name: str, title: str = ""):
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    labels = [FEATURE_VI.get(f, f) for f in series.index][::-1]
    vals = series.to_numpy()[::-1]
    ax.barh(labels, vals, height=0.6, color=COLORS["LightGBM"], edgecolor="white", linewidth=2, zorder=3)
    for i, v in enumerate(vals):
        ax.text(v + vals.max() * 0.01, i, fmt(v), va="center", color=INK, fontsize=10.5)
    ax.set_xlim(0, vals.max() * 1.15)
    ax.set_xlabel(xlabel)
    if title:
        ax.set_title(title, loc="left")
    ax.grid(axis="y", visible=False)
    _save(fig, name)


def fig17_18_importance(lgb, Xte, cols):
    gain = lgb.get_feature_importances("gain").head(10).set_index("feature")["importance_gain"]
    _hbar(gain / 1000, "Tổng Tree Gain (nghìn)", lambda v: f"{v:,.1f}k", "17_feature_importance_gain.png",
          title="Xếp hạng feature theo độ quan trọng (Tree Gain)")
    shap_vals, _ = lgb.explain(Xte.iloc[:1000])
    shap_s = pd.Series(np.abs(shap_vals).mean(axis=0), index=cols).sort_values(ascending=False).head(10)
    _hbar(shap_s, "Mức ảnh hưởng trung bình đến dự đoán (|SHAP|, log-odds)", lambda v: f"{v:.3f}",
          "18_shap_summary_bar.png", title="Xếp hạng ảnh hưởng đến khả năng quay lại")


def fig33_backtest():
    folds = pd.read_csv(REPORTS_DIR / "backtest_folds.csv")
    auc = folds.pivot(index="test_cutoff", columns="model", values="roc_auc")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.35, 1]})
    for key in ["LightGBM", "Logistic_Regression", "Frequency_Rate_60d"]:
        ax1.plot(auc.index, auc[key], color=COLORS[key], marker=MARKERS[key], markersize=8, linewidth=2,
                 markeredgecolor="white", markeredgewidth=1.5, label=f"{LABELS[key]} (TB {auc[key].mean():.3f})")
    ax1.set_xticks(auc.index)
    ax1.set_xlabel("Mốc chốt test T (ngày); mỗi fold huấn luyện lại chỉ bằng dữ liệu trước T")
    ax1.set_ylabel("ROC-AUC")
    ax1.set_title("A. ROC-AUC qua 7 fold thời gian", loc="left")
    ax1.legend(loc="lower left", ncol=1)
    ax1.set_ylim(0.835, 0.885)
    ax1.text(auc.index[-1], 0.8365, f"Heuristic: TB {auc['Heuristic_Rule'].mean():.3f} (ngoài khung)",
             ha="right", color=INK_2, fontsize=10)

    # B. paired difference LightGBM - Logistic per fold with 95% CI (written by src.pipelines.backtest)
    comps = pd.read_csv(REPORTS_DIR / "backtest_comparisons.csv")
    d = (comps[comps["vs"] == "Logistic_Regression"]
         .rename(columns={"test_cutoff": "T", "ci_low": "lo", "ci_high": "hi"})[["T", "diff", "lo", "hi"]]
         .sort_values("T"))
    ax2.axhline(0, color=INK_2, linewidth=1.2)
    sig = (d["lo"] > 0).to_numpy()
    for (_, r), s in zip(d.iterrows(), sig):
        ax2.errorbar(r["T"], r["diff"], yerr=[[r["diff"] - r["lo"]], [r["hi"] - r["diff"]]], fmt="o",
                     color=COLORS["LightGBM"], markersize=8, capsize=5, elinewidth=2,
                     markerfacecolor=COLORS["LightGBM"] if s else "white", markeredgewidth=2)
    ax2.set_xticks(d["T"])
    ax2.set_xlabel("Mốc chốt test T (ngày)")
    ax2.set_ylabel("Δ ROC-AUC (LightGBM − Logistic)")
    ax2.set_title("B. Chênh lệch ghép cặp, CI 95%", loc="left")
    ax2.set_ylim(d["lo"].min() - 0.0022, d["hi"].max() + 0.001)
    ax2.text(d["T"].iloc[-1], d["lo"].min() - 0.0015,
             "● CI 95% loại trừ 0    ○ chưa có ý nghĩa", ha="right", color=INK_2, fontsize=10)
    fig.tight_layout()
    _save(fig, "33_rolling_backtest_auc.png")


def fig34_ablation(n=15):
    """Leave one group out: drop in validation ROC-AUC when each group is removed from the full pool."""
    res = pd.read_csv(REPORTS_DIR / "feature_ablation.csv")
    full = res.iloc[0]
    sub = res.iloc[1:].sort_values("lgb_val_drop", ascending=False).head(n).copy()
    sub["label"] = [f"{GROUP_VI.get(g, g)} ({int(k)})" for g, k in zip(sub["group"], sub["group_size"])]
    noise = full["lgb_val_auc_std"]
    y = np.arange(len(sub))[::-1]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2), sharey=True)
    panels = [
        (ax1, "lgb_val_drop", "LightGBM", f"A. LightGBM (đủ {int(full['n_features'])}: Val ROC-AUC {full['lgb_val_auc']:.4f})"),
        (ax2, "lr_val_drop", "Logistic_Regression", f"B. Logistic Regression (đủ: {full['lr_val_auc']:.4f})"),
    ]
    vals = sub[["lgb_val_drop", "lr_val_drop"]].to_numpy()
    hi = max(0.0010, vals.max()) * 1.35
    lo = min(-0.0005, vals.min() * 1.6)
    for ax, col, key, title in panels:
        if key == "LightGBM":
            ax.axvspan(-2 * noise, 2 * noise, color=GRID, alpha=0.8, zorder=1)
        ax.axvline(0, color=INK_2, linewidth=1.2, zorder=2)
        ax.scatter(sub[col], y, s=90, marker=MARKERS[key], color=COLORS[key], edgecolor="white", linewidth=1.5, zorder=3)
        for yi, v in zip(y, sub[col]):
            ax.text(v + (hi - lo) * (0.015 if v >= 0 else -0.015), yi, f"{v:+.4f}".replace("-0.0000", "+0.0000"),
                    va="center", ha="left" if v >= 0 else "right", color=INK, fontsize=11)
        ax.set_xlim(lo, hi)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    ax1.set_xlabel(f"Điểm giảm khi bỏ nhóm (TB 3 seed; vùng xám = ±2σ nhiễu seed, σ = {noise:.4f})")
    ax2.set_xlabel("Điểm giảm khi bỏ nhóm (mô hình tất định)")
    ax1.set_yticks(y, sub["label"])
    ax1.tick_params(axis="y", labelsize=12)
    fig.suptitle(f"Bỏ từng nhóm khỏi bộ đủ {int(full['n_features'])} đặc điểm: {n} nhóm có mức giảm lớn nhất "
                 "(số trong ngoặc = số đặc điểm của nhóm)", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    _save(fig, "34_feature_ablation.png")


def fig35_feature_selection():
    """Validation ROC-AUC vs number of features (top-k by tree gain) + backtest check of the chosen set."""
    with plt.rc_context({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 12.5,
                         "xtick.labelsize": 12, "ytick.labelsize": 11.5}):
        _fig35()


def _fig35():
    exp = REPORTS_DIR / "experiments"
    sel = pd.read_csv(exp / "feature_selection.csv")
    bt = pd.read_csv(exp / "feature_selection_backtest.csv")
    full = sel[sel["stage"] == "baseline"].iloc[0]
    n_all = int(full["n_features"])
    curve = sel[sel["stage"].str.startswith(("1.", "3."))].sort_values("n_features")  # top-k + filtered set
    chosen_n = len(SELECTED_FEATURES)
    chosen = sel[sel["n_features"] == chosen_n].iloc[-1]
    blue, orange = COLORS["LightGBM"], COLORS["Logistic_Regression"]

    fig = plt.figure(figsize=(14, 5.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.8, 1, 1], wspace=0.35)
    ax1, ax2, ax3 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])

    # A. top-k curve (evenly spaced k); dashed = all features; star = chosen set
    pos = np.arange(len(curve))
    ax1.axhline(full["val_roc_auc"], color=INK_2, linestyle="--", linewidth=1.3)
    ax1.text(pos[0], full["val_roc_auc"], f"Cả {n_all}: {full['val_roc_auc']:.4f}", ha="left", va="bottom",
             color=INK_2, fontsize=10)
    ax1.plot(pos, curve["val_roc_auc"], color=blue, marker="o", markersize=7, linewidth=2,
             markeredgecolor="white", markeredgewidth=1.3, label="Top-k theo xếp hạng feature")
    xs = np.interp(chosen_n, curve["n_features"], pos)
    ax1.scatter([xs], [chosen["val_roc_auc"]], s=260, marker="*", color=orange, zorder=5, edgecolor="white",
                linewidth=1, label="Bộ được chọn")
    ax1.annotate(f"Chọn {chosen_n}: {chosen['val_roc_auc']:.4f}", (xs, chosen["val_roc_auc"]), xytext=(-14, 0),
                 textcoords="offset points", ha="right", va="center", fontsize=11, fontweight="bold", color=INK)
    lo = min(curve["val_roc_auc"].min(), full["val_roc_auc"])
    hi = max(curve["val_roc_auc"].max(), chosen["val_roc_auc"], full["val_roc_auc"])
    ax1.set_ylim(lo - (hi - lo) * 0.08, hi + (hi - lo) * 0.25)
    ax1.set_xticks(pos, [str(n) for n in curve["n_features"]], fontsize=9.5)
    ax1.set_xlabel(f"Số tính năng giữ lại (từ {n_all}; điểm cuối = sau bước lọc thống kê)")
    ax1.set_ylabel("ROC-AUC (TB 3 seed)")
    ax1.set_title("A. ROC-AUC trên Validation", loc="left")
    ax1.legend(loc="lower right", fontsize=10)

    # B, C. backtest means (differences are small: dots, no truncated bars)
    names, labels, colors = ["all", "chosen"], [f"Cả {n_all}", f"Chọn {chosen_n}"], ["#9fc3ee", blue]
    for ax, metric, title, fmt in [(ax2, "auc", "B. ROC-AUC backtest", "{:.4f}"),
                                   (ax3, "bss", "C. Brier Skill Score", "{:.3f}")]:
        vals = [bt[f"{metric}_{n}"].mean() for n in names]
        for i, (v, c) in enumerate(zip(vals, colors)):
            ax.scatter(i, v, s=130, color=c, edgecolor="white", linewidth=1.5, zorder=3)
            ax.text(i, v, "  " + fmt.format(v), va="center", ha="left", fontsize=10.5, color=INK)
        lo, hi = min(vals), max(vals)
        pad = max((hi - lo) * 1.5, 0.002 if metric == "auc" else 0.01)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlim(-0.5, 1.9)
        ax.set_xticks(range(2), labels)
        ax.set_title(title, loc="left")
        ax.grid(False, axis="x")
    fig.tight_layout()
    _save(fig, "35_feature_selection.png")


def fig36_data_split():
    """Train / validation / test cutoffs on the label-window grid, each with its label window."""
    from matplotlib.patches import Rectangle
    H = time_config.prediction_window_days
    sets = [("Test", time_config.test_cutoffs, "#1baf7a"),
            ("Validation", time_config.val_cutoffs, COLORS["Logistic_Regression"]),
            ("Train", time_config.train_cutoffs, COLORS["LightGBM"])]
    role = {"Train": "học", "Validation": "dừng học, chọn đặc điểm", "Test": "chấm điểm cuối, dùng 1 lần"}

    with plt.rc_context({"font.size": 15, "axes.titlesize": 16.5}):
        fig, (axA, axB) = plt.subplots(2, 1, figsize=(11.5, 6.6), gridspec_kw={"height_ratios": [1.25, 1]})

        # A. overview
        axA.axvspan(0, 200, color=GRID, alpha=0.6, zorder=0)
        axA.text(100, 0.1, "Ngày 1–200:\nchỉ làm lịch sử", ha="center", va="bottom", fontsize=13.5, color=INK_2)
        for row, (name, cuts, color) in enumerate(sets):
            for t0 in cuts:
                axA.add_patch(Rectangle((t0, row + 0.08), H, 0.45, facecolor=color, edgecolor="white", linewidth=1.2))
            rows_n = f"{len(cuts) * 2500:,}".replace(",", ".")
            # label above its own row, inside the axes
            axA.text(210, row + 0.75, f"{name} ({role[name]}): {len(cuts)} cutoff, ngày {cuts[0]}–{cuts[-1]}, {rows_n} dòng",
                     ha="left", va="center", fontsize=14, color=INK)
        axA.set_xlim(0, 722)
        axA.set_ylim(-0.05, 3.05)
        axA.set_yticks([])
        axA.set_xticks([1, 100, 200, 300, 400, 508, 606, 711],
                       ["1", "100", "200", "300", "400", "508", "606", "711\n(hết dữ liệu)"])
        axA.tick_params(axis="x", labelsize=13.5)
        axA.set_xlabel("Ngày (DAY)")
        axA.grid(False)
        for sp in ["left", "right", "top"]:
            axA.spines[sp].set_visible(False)
        axA.set_title(f"A. Mỗi ô = {H} ngày nhãn sau một cutoff; ngày 201–{time_config.test_cutoffs[-1] + H} làm nhãn đúng một lần",
                      loc="left")

        # B. zoom on the train -> validation boundary
        lo, hi = 452, 540
        examples = [(466, "Train", COLORS["LightGBM"]), (480, "Train", COLORS["LightGBM"]),
                    (494, "Train", COLORS["LightGBM"]), (508, "Validation", COLORS["Logistic_Regression"]),
                    (522, "Validation", COLORS["Logistic_Regression"])]
        for i, (t0, name, color) in enumerate(examples):
            y = len(examples) - 1 - i
            axB.plot([lo, t0], [y + 0.5, y + 0.5], color=color, alpha=0.35, linewidth=5, solid_capstyle="butt")
            axB.add_patch(Rectangle((t0, y + 0.2), H, 0.6, facecolor=color, edgecolor="white", linewidth=1.2))
            axB.plot([t0, t0], [y + 0.1, y + 0.9], color=INK, linewidth=1.6)
            axB.text(t0 + H + 1.5, y + 0.5, f"{name} {t0}: nhãn = mua trong ({t0}, {t0 + H}]",
                     va="center", fontsize=14.3, color=INK)
        axB.text(lo + 1, -0.62, "Thanh mờ = lịch sử dùng tính đặc điểm (mọi ngày ≤ cutoff, từ ngày 1)",
                 fontsize=13.7, color=INK_2, va="center")
        axB.set_xlim(lo, hi + 48)
        axB.set_ylim(-1.0, len(examples))
        axB.set_yticks([])
        axB.set_xticks([466, 480, 494, 508, 522, 536])
        axB.tick_params(axis="x", labelsize=13.5)
        axB.set_xlabel("Ngày (DAY)")
        axB.grid(False)
        for sp in ["left", "right", "top"]:
            axB.spines[sp].set_visible(False)
        axB.set_title("B. Giáp ranh: nhãn của cutoff 494 (train) kết thúc đúng tại cutoff 508 (validation)",
                      loc="left")
        fig.tight_layout()
        _save(fig, "36_data_split_timeline.png")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    _style()
    perf = json.loads((REPORTS_DIR / "model_performance_summary.json").read_text(encoding="utf-8"))
    y, probs, lgb, Xte, cols = _test_predictions()
    fig13_reliability(y, probs, perf)
    fig14_benchmark(y, probs, perf)
    fig15_decile(y, probs, perf)
    fig16_gains(y, probs)
    fig17_18_importance(lgb, Xte, cols)
    fig33_backtest()
    fig34_ablation()
    fig35_feature_selection()
    fig36_data_split()


if __name__ == "__main__":
    main()

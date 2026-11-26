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
}
LABELS = {
    "LightGBM": "LightGBM",
    "Logistic_Regression": "Logistic Regression",
    "Frequency_Rate_60d": "Quy tắc tần suất (60 ngày)",
    "Heuristic_Rule": "Heuristic đúng nhịp",
}
MARKERS = {"LightGBM": "o", "Logistic_Regression": "s", "Frequency_Rate_60d": "D", "Heuristic_Rule": "^"}
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

from src.features.production import FEATURE_VI as _FEATURE_VI, SELECTED_FEATURES, make_extractor  # noqa: E402

FEATURE_VI = dict(_FEATURE_VI)
GROUP_VI = {
    "category_breadth": "Độ rộng ngành hàng",
    "gas_trips": "Giỏ chỉ đổ xăng",
    "regularity": "Nhịp đều đặn (CV)",
    "basket_mix": "Nhãn riêng / đồ tươi",
    "coupon_campaign": "Coupon & chiến dịch",
    "causal_store": "Trưng bày / tờ rơi",
    "personal_survival": "Xác suất quay lại cá nhân",
    "hit_rate_history": "Tỷ lệ trúng 14 ngày (quá khứ)",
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
    ax.set_ylabel("Tỷ lệ mua thực tế trong 14 ngày (%)")
    ax.set_xlabel("Decile xác suất dự báo (D1 = cao nhất), mỗi decile 500 lượt quan sát")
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


def _hbar(series: pd.Series, xlabel: str, fmt, name: str):
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    labels = [FEATURE_VI.get(f, f) for f in series.index][::-1]
    vals = series.to_numpy()[::-1]
    ax.barh(labels, vals, height=0.6, color=COLORS["LightGBM"], edgecolor="white", linewidth=2, zorder=3)
    for i, v in enumerate(vals):
        ax.text(v + vals.max() * 0.01, i, fmt(v), va="center", color=INK, fontsize=10.5)
    ax.set_xlim(0, vals.max() * 1.15)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    _save(fig, name)


def fig17_18_importance(lgb, Xte, cols):
    gain = lgb.get_feature_importances("gain").head(10).set_index("feature")["importance_gain"]
    _hbar(gain / 1000, "Tổng Tree Gain (nghìn)", lambda v: f"{v:,.1f}k", "17_feature_importance_gain.png")
    shap_vals, _ = lgb.explain(Xte.iloc[:1000])
    shap_s = pd.Series(np.abs(shap_vals).mean(axis=0), index=cols).sort_values(ascending=False).head(10)
    _hbar(shap_s, "Tác động trung bình |SHAP| lên log-odds", lambda v: f"{v:.3f}", "18_shap_summary_bar.png")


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


def fig34_ablation():
    res = pd.read_csv(REPORTS_DIR / "feature_ablation.csv")
    core = res.iloc[0]
    sub = res.iloc[1:].copy()
    n_new = int(res.iloc[-1]["n_features"] - core["n_features"])
    sub["label"] = [GROUP_VI.get(c.replace("core + ", ""), f"Tất cả {n_new} tính năng mới") for c in sub["config"]]
    sub["delta_lr_val_auc"] = sub["lr_val_auc"] - core["lr_val_auc"]
    noise = core["lgb_val_auc_std"]
    y = np.arange(len(sub))[::-1]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.4), sharey=True)
    panels = [
        (ax1, "delta_lgb_val_auc", "LightGBM", f"A. LightGBM (lõi: Val ROC-AUC {core['lgb_val_auc']:.4f})"),
        (ax2, "delta_lr_val_auc", "Logistic_Regression", f"B. Logistic Regression (lõi: {core['lr_val_auc']:.4f})"),
    ]
    lim = max(0.0012, sub[["delta_lgb_val_auc", "delta_lr_val_auc"]].abs().to_numpy().max() * 1.45)
    for ax, col, key, title in panels:
        if key == "LightGBM":
            ax.axvspan(-2 * noise, 2 * noise, color=GRID, alpha=0.8, zorder=1, label=f"±2σ nhiễu giữa seed (σ = {noise:.4f})")
        ax.axvline(0, color=INK_2, linewidth=1.2, zorder=2)
        ax.scatter(sub[col], y, s=80, marker=MARKERS[key], color=COLORS[key], edgecolor="white", linewidth=1.5, zorder=3)
        for yi, v in zip(y, sub[col]):
            ax.text(v + (0.00008 if v >= 0 else -0.00008) * lim / 0.0012, yi, f"{v:+.4f}", va="center",
                    ha="left" if v >= 0 else "right", color=INK, fontsize=10)
        ax.set_xlim(-lim, lim)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, symmetric=True))
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    ax1.set_xlabel(f"Δ ROC-AUC trên Validation (TB 3 seed; vùng xám = ±2σ nhiễu seed, σ = {noise:.4f})")
    ax2.set_xlabel("Δ ROC-AUC trên Validation (mô hình tất định)")
    ax1.set_yticks(y, sub["label"])
    fig.tight_layout()
    _save(fig, "34_feature_ablation.png")


def fig35_feature_selection():
    """Validation ROC-AUC vs number of features (top-k by tree gain) + backtest check of the chosen set."""
    exp = REPORTS_DIR / "experiments"
    sel = pd.read_csv(exp / "feature_selection.csv")
    bt = pd.read_csv(exp / "feature_selection_backtest.csv")
    core = sel.loc[sel["config"].str.startswith("core"), "val_roc_auc"].iloc[0]
    curve = sel[sel["method"] == "top-k gain"][["n_features", "val_roc_auc"]]
    allrow = sel[sel["config"].str.startswith("all")][["n_features", "val_roc_auc"]]
    curve = pd.concat([curve, allrow]).sort_values("n_features")
    chosen_n = len(SELECTED_FEATURES)
    blue = COLORS["LightGBM"]

    fig = plt.figure(figsize=(14, 5.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.7, 1, 1], wspace=0.35)
    ax1, ax2, ax3 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])

    # A. evenly spaced positions (k values are uneven); dashed line = 27 core features
    pos = np.arange(len(curve))
    ax1.axhline(core, color=INK_2, linestyle="--", linewidth=1.3)
    ax1.text(pos[-1], core - 0.00012, f"27 tính năng lõi: {core:.4f}", ha="right", va="top", color=INK_2, fontsize=10)
    ax1.plot(pos, curve["val_roc_auc"], color=blue, marker="o", markersize=7, linewidth=2,
             markeredgecolor="white", markeredgewidth=1.3)
    i_pick = int(np.where(curve["n_features"].to_numpy() == chosen_n)[0][0])
    v_pick = curve["val_roc_auc"].iloc[i_pick]
    ax1.scatter([i_pick], [v_pick], s=200, facecolor="none", edgecolor=blue, linewidth=2.2, zorder=5)
    ax1.annotate(f"Chọn {chosen_n}: {v_pick:.4f}", (i_pick, v_pick), xytext=(0, -28), textcoords="offset points",
                 ha="center", fontsize=11, fontweight="bold", color=INK)
    ax1.set_xticks(pos, [str(n) for n in curve["n_features"]])
    ax1.set_xlabel("Số tính năng giữ lại (top theo độ quan trọng trong LightGBM trên cả 104)")
    ax1.set_ylabel("ROC-AUC trên Validation (TB 3 seed)")
    ax1.set_title("A. Chọn số lượng tính năng trên Validation", loc="left")

    # B, C. backtest means as dots (differences are small: no truncated bars)
    names = ["core", "compact", "chosen"]
    compact_n = int(sel.loc[sel["config"] == "top 35", "n_features"].iloc[0]) if (sel["config"] == "top 35").any() else 35
    labels = ["27 lõi", f"Top {compact_n}", f"Top {chosen_n}"]
    colors = ["#8a8986", "#9fc3ee", blue]
    for ax, metric, title, fmt in [(ax2, "auc", "B. ROC-AUC backtest (TB 7 fold)", "{:.4f}"),
                                   (ax3, "bss", "C. Brier Skill Score backtest", "{:.3f}")]:
        vals = [bt[f"{metric}_{n}"].mean() for n in names]
        for i, (v, c) in enumerate(zip(vals, colors)):
            ax.scatter(i, v, s=130, color=c, edgecolor="white", linewidth=1.5, zorder=3)
            ax.text(i, v, "  " + fmt.format(v), va="center", ha="left", fontsize=10.5, color=INK)
        lo, hi = min(vals), max(vals)
        pad = (hi - lo) * 0.6 + 1e-4
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlim(-0.5, 2.9)
        ax.set_xticks(range(3), labels)
        ax.set_title(title, loc="left")
        ax.grid(False, axis="x")
    fig.tight_layout()
    _save(fig, "35_feature_selection.png")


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


if __name__ == "__main__":
    main()

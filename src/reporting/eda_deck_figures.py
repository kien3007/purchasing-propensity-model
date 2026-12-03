# -*- coding: utf-8 -*-
"""
EDA slide figures (deck docs/presentation/eda_data_quality_presentation.tex and the EDA part
of docs/presentation/index.html). Brought into the repository from the former untracked scripts
scripts/regenerate_presentation_figures.py and scripts/generate_deep_dive_figures.py.

The plotting code keeps the original visual style; every number is now computed from the
raw data (see src/reporting/eda_stats.py) instead of being typed into arrays.

Usage:
    python -m src.reporting.eda_deck_figures
"""
import logging

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config.settings import REPORTS_DIR
from src.reporting import eda_stats as es

logger = logging.getLogger(__name__)
FIG_DIR = REPORTS_DIR / "figures"

# Set global matplotlib styles
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['font.size'] = 11
plt.rcParams['axes.edgecolor'] = '#bbbbbb'
plt.rcParams['axes.linewidth'] = 0.9
plt.rcParams['grid.color'] = '#e0e0e0'
plt.rcParams['grid.linestyle'] = '--'
plt.rcParams['grid.alpha'] = 0.7

cutoffs = es.EDA_CUTOFFS
P_COLOR = '#1f77b4'  # Unified blue color for all percentage lines
MIN_CELL = 20        # strata with fewer households (on average) are not plotted

# Populated by _setup()
EDA = None
df_trans = df_prod = df_demo = df_camp = df_camp_desc = df_redempt = baskets = con = None
BASE_RATE = None


def _setup():
    global EDA, df_trans, df_prod, df_demo, df_camp, df_camp_desc, df_redempt, baskets, con, BASE_RATE
    EDA = es.EDAData.load()
    df_trans, df_prod, df_demo = EDA.trans, EDA.prod, EDA.demo
    df_redempt, baskets = EDA.redempt, EDA.baskets
    from src.data.loader import load_campaigns
    df_camp_desc, df_camp = load_campaigns()
    con = duckdb.connect()
    for name, frame in [('df_trans', df_trans), ('df_prod', df_prod), ('df_demo', df_demo), ('baskets', baskets),
                        ('df_camp', df_camp), ('df_camp_desc', df_camp_desc), ('df_redempt', df_redempt)]:
        con.register(name, frame)
    from src.data.loader import perishable_mask
    con.register('df_perish', df_prod.loc[perishable_mask(df_prod), ['PRODUCT_ID']])
    BASE_RATE = round(es.base_rate(EDA), 2)


def _pct(v):
    return np.nan if pd.isna(v) else float(v)


def _bar_line_panel(ax, labels, n, p, title, marker, ylim_n, ylim_p, legend_loc, highlight_last=False):
    """Original style: bars = household count (left axis), line = P(Y=1) (right axis)."""
    x = np.arange(len(labels))
    colors = ['#cbd5e1'] * len(labels)
    edges = ['#94a3b8'] * len(labels)
    if highlight_last:
        colors[-1], edges[-1] = '#fed7aa', '#f97316'
    bars = ax.bar(x, n, width=0.45, color=colors, edgecolor=edges, linewidth=1.1, label='Số hộ (trục trái)', zorder=2)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + ylim_n * 0.012, f'{int(round(h)):,} hộ',
                ha='center', va='bottom', fontsize=8.8, fontweight='bold', color='#475569')
    ax.set_ylabel('Số lượng hộ gia đình (hộ)', fontsize=10.0, fontweight='bold', color='#475569')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.0, fontweight='bold')
    ax.set_ylim(0, ylim_n)
    ax.tick_params(axis='y', labelcolor='#475569')
    ax.grid(True, linestyle='--', alpha=0.35, axis='y')

    twin = ax.twinx()
    twin.axhline(BASE_RATE, color='#ea580c', linestyle='--', linewidth=1.4, label=f'Base rate ({BASE_RATE:.1f}%)', zorder=3)
    twin.plot(x, p, color=P_COLOR, linewidth=2.6, marker=marker, markersize=8.0, label='P(Y=1) (trục phải)', zorder=4)
    for xp, yp in zip(x, p):
        y_off = -14 if yp < BASE_RATE else 8
        v_align = 'top' if yp < BASE_RATE else 'bottom'
        twin.annotate(f'{yp:.1f}%', (xp, yp), textcoords='offset points', xytext=(0, y_off),
                      ha='center', va=v_align, fontsize=9.8, fontweight='bold', color=P_COLOR, zorder=6)
    twin.set_ylabel('Xác suất P(Y=1) (%)', fontsize=10.0, fontweight='bold', color=P_COLOR)
    twin.set_ylim(*ylim_p)
    twin.tick_params(axis='y', labelcolor=P_COLOR)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = twin.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc=legend_loc, fontsize=8.5, frameon=True, facecolor='white', framealpha=0.95)
    ax.set_title(title, fontsize=11.5, fontweight='bold', pad=10)


# ==============================================================================
# 1. 01_horizon_selection_curve.png
# ==============================================================================
def make_fig_01():
    horizons = [1, 2, 3, 5, 7, 10, 14, 21, 28, 35, 42, 56]
    h_res = {h: [] for h in horizons}
    for t0 in cutoffs:
        for h in horizons:
            fut = baskets[(baskets['DAY'] > t0) & (baskets['DAY'] <= t0 + h)]
            pct = fut['household_key'].nunique() / 2500.0 * 100
            h_res[h].append(pct)

    h_means = [np.mean(h_res[h]) for h in horizons]
    h_stds = [np.std(h_res[h]) for h in horizons]

    fig, ax = plt.subplots(figsize=(9.2, 5.2), constrained_layout=True)
    ax.plot(horizons, h_means, marker='o', color='#1f77b4', linewidth=2.8, markersize=7, label='Tỷ lệ hộ mua tích lũy')
    ax.fill_between(horizons, np.array(h_means) - np.array(h_stds), np.array(h_means) + np.array(h_stds), color='#1f77b4', alpha=0.18)

    H = es.HORIZON
    val_h = h_means[horizons.index(H)]
    ax.scatter([H], [val_h], color='#d95f02', s=130, zorder=6)
    ax.axvline(H, color='#d95f02', linestyle='--', linewidth=1.8, alpha=0.8, zorder=3)
    ax.axhline(val_h, color='#d95f02', linestyle=':', linewidth=1.2, alpha=0.6, zorder=3)

    # Offset callout box to the right so vertical line never cuts through text
    ax.annotate(f'Cửa sổ chuẩn: {H} ngày\nTỷ lệ mua: {val_h:.1f}%',
                xy=(H, val_h), xytext=(H + 12, val_h - 16),
                fontweight='bold', fontsize=11,
                bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='#d95f02', lw=1.5, zorder=10),
                arrowprops=dict(arrowstyle="->", color="#d95f02", lw=1.8))

    ax.set_xlabel('Độ dài chân trời dự báo (Số ngày)', fontweight='bold', fontsize=11.5)
    ax.set_ylabel('Tỷ lệ hộ mua hàng (%)', fontweight='bold', fontsize=11.5)
    ax.set_title('Tỷ lệ hộ mua hàng theo chân trời dự báo', pad=12, fontsize=13, fontweight='bold')
    ax.set_xlim(0, 58)
    ax.set_ylim(0, 100)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(loc='lower right', frameon=True, facecolor='white', framealpha=0.95, fontsize=10.5)
    plt.savefig(FIG_DIR / '01_horizon_selection_curve.png', dpi=180, bbox_inches='tight')
    plt.close()
    logger.info("01_horizon_selection_curve.png")


# ==============================================================================
# 2. 10_recency_frequency_heatmap.png
# ==============================================================================
def make_fig_10():
    rf_runs = []
    for t0 in cutoffs:
        q = f"""
        WITH hist AS (
            SELECT 
                h.household_key,
                COALESCE(MAX(b.DAY), -999) AS last_day,
                COUNT(b.BASKET_ID) AS baskets_90d
            FROM (SELECT DISTINCT household_key FROM df_trans) h
            LEFT JOIN baskets b ON h.household_key = b.household_key AND b.DAY <= {t0} AND b.DAY > {t0 - 90}
            GROUP BY 1
        ),
        fut AS (
            SELECT DISTINCT household_key FROM baskets WHERE DAY > {t0} AND DAY <= {t0 + es.HORIZON}
        )
        SELECT 
            CASE 
                WHEN h.last_day = -999 OR ({t0} - h.last_day) > 30 THEN '> 30 ngày'
                WHEN ({t0} - h.last_day) <= 3 THEN '0 - 3 ngày'
                WHEN ({t0} - h.last_day) <= 7 THEN '4 - 7 ngày'
                WHEN ({t0} - h.last_day) <= 14 THEN '8 - 14 ngày'
                ELSE '15 - 30 ngày'
            END AS rec_tier,
            CASE 
                WHEN h.baskets_90d = 0 THEN '0 giỏ'
                WHEN h.baskets_90d <= 5 THEN '1 - 5 giỏ'
                WHEN h.baskets_90d <= 15 THEN '6 - 15 giỏ'
                ELSE '≥ 16 giỏ'
            END AS freq_tier,
            COUNT(*) AS n_hh,
            ROUND(SUM(CASE WHEN f.household_key IS NOT NULL THEN 1 ELSE 0 END)*100.0 / COUNT(*), 1) AS p_y1
        FROM hist h
        LEFT JOIN fut f ON h.household_key = f.household_key
        GROUP BY 1, 2
        """
        rf_runs.append(con.execute(q).df())

    df_rf = pd.concat(rf_runs).groupby(['rec_tier', 'freq_tier']).agg(
        n=('n_hh', 'mean'), p=('p_y1', 'mean')
    ).reset_index()

    rec_order = ['0 - 3 ngày', '4 - 7 ngày', '8 - 14 ngày', '15 - 30 ngày', '> 30 ngày']
    freq_order = ['0 giỏ', '1 - 5 giỏ', '6 - 15 giỏ', '≥ 16 giỏ']

    matrix_p = df_rf.pivot(index='rec_tier', columns='freq_tier', values='p').reindex(index=rec_order, columns=freq_order)
    matrix_n = df_rf.pivot(index='rec_tier', columns='freq_tier', values='n').reindex(index=rec_order, columns=freq_order).fillna(0)

    # Clean cell annotations: ONLY percentage, NO household count!
    annot_matrix = np.empty(matrix_p.shape, dtype=object)
    for i in range(len(rec_order)):
        for j in range(len(freq_order)):
            val_p = matrix_p.iloc[i, j]
            if np.isnan(val_p) or matrix_n.iloc[i, j] == 0:
                annot_matrix[i, j] = "-"
            else:
                annot_matrix[i, j] = f"{val_p:.1f}%"

    fig, ax = plt.subplots(figsize=(9.2, 5.0), constrained_layout=True)
    sns.heatmap(matrix_p, annot=annot_matrix, fmt='', cmap='YlGnBu', cbar_kws={'label': 'Xác suất mua hàng P(Y=1) (%)'},
                vmin=10, vmax=100, linewidths=1.5, linecolor='white', ax=ax,
                annot_kws={'fontsize': 11.5, 'fontweight': 'bold'})

    ax.set_title("Xác suất mua hàng theo Recency và Frequency", fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel("Tần suất mua sắm trong 90 ngày", fontsize=11, fontweight='bold', labelpad=8)
    ax.set_ylabel("Khoảng cách lần mua cuối", fontsize=11, fontweight='bold', labelpad=10)
    
    # Strictly horizontal tick labels to prevent any vertical collision!
    ax.set_yticklabels(rec_order, rotation=0, va='center', fontsize=10.5, fontweight='bold')
    ax.set_xticklabels(freq_order, rotation=0, ha='center', fontsize=10.5, fontweight='bold')

    plt.savefig(FIG_DIR / '10_recency_frequency_heatmap.png', dpi=180, bbox_inches='tight')
    plt.close()
    logger.info("10_recency_frequency_heatmap.png")


# ==============================================================================
# 3. 11_stratified_spend_breadth.png
# ==============================================================================
def make_fig_11():
    st = es.stratified_spend_breadth(EDA)
    active = st['active_base_rate']
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.8), constrained_layout=True)
    freq_tiers = ["Tần suất thấp: 1-5 chuyến", "Tần suất vừa: 6-15 chuyến", "Tần suất cao: ≥16 chuyến"]
    markers = ['o', 's', '^']

    def series(table, tier, cats):
        sub = table.xs(tier, level=0) if tier in table.index.get_level_values(0) else pd.DataFrame(columns=['n', 'p'])
        sub = sub.reindex(cats)
        return [np.nan if (pd.isna(n) or n < MIN_CELL) else p for n, p in zip(sub['n'], sub['p'])]

    for ax, key, cats, title, xlabel in [
        (ax1, 'spend', ['< $100', '$100 - $300', '$300 - $700', '≥ $700'],  "A. Chi tiêu theo tầng tần suất", "Mức chi tiêu trong 90 ngày"),
        (ax2, 'breadth', ['1 - 4 ngành', '5 - 10 ngành', '≥ 11 ngành'], "B. Độ rộng ngành theo tầng tần suất", "Số lượng ngành hàng đã mua"),
    ]:
        x = np.arange(len(cats))
        ax.axhline(active, color='#ea580c', linestyle='--', linewidth=1.5, label=f'Base rate active: {active:.1f}%', zorder=2)
        ax.axhline(BASE_RATE, color='#888888', linestyle=':', linewidth=1.2, label=f'Base rate toàn mẫu: {BASE_RATE:.1f}%', zorder=2)
        for tier, mk in zip(freq_tiers, markers):
            vals = series(st[key], tier, cats)
            ax.plot(x, vals, marker=mk, linewidth=2.2, color=P_COLOR, label=tier, markersize=7.5, zorder=4)
            for xi, v in zip(x, vals):
                if not np.isnan(v):
                    ax.annotate(f'{v:.1f}%', (xi, v), textcoords='offset points', xytext=(0, 8), ha='center', va='bottom',
                                fontsize=9.2, fontweight='bold', color=P_COLOR)
        ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
        ax.set_xlabel(xlabel, fontsize=10.5, fontweight='bold')
        ax.set_ylabel("Xác suất mua hàng P(Y=1) (%)", fontsize=10.5, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([c.replace('$', r'\$') for c in cats], fontsize=10.0, fontweight='bold')
        ax.set_ylim(0, 108)
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend(loc='lower right', fontsize=8.8, frameon=True, facecolor='white', framealpha=0.95)

    plt.savefig(FIG_DIR / '11_stratified_spend_breadth.png', dpi=180, bbox_inches='tight')
    plt.close()
    logger.info("11_stratified_spend_breadth.png")


# ==============================================================================
# 4. 05_p_y1_perishable_recency.png
#    (A) what counts as fresh food, (B) P(Y=1) by days since the last fresh-food purchase
# ==============================================================================
def _perishable_recency_tiers():
    per_res = []
    for t0 in cutoffs:
        q = f"""
        WITH last_p AS (
            SELECT t.household_key, MAX(t.DAY) AS last_p_day
            FROM df_trans t
            JOIN df_perish p ON t.PRODUCT_ID = p.PRODUCT_ID
            WHERE t.DAY <= {t0} AND t.SALES_VALUE > 0
            GROUP BY 1
        ),
        all_hh AS (SELECT DISTINCT household_key FROM df_trans),
        fut AS (SELECT DISTINCT household_key FROM baskets WHERE DAY > {t0} AND DAY <= {t0 + es.HORIZON})
        SELECT
            CASE
                WHEN l.last_p_day IS NULL OR ({t0} - l.last_p_day) > 30 THEN '> 30 ngày'
                WHEN ({t0} - l.last_p_day) <= 3 THEN '0 - 3 ngày'
                WHEN ({t0} - l.last_p_day) <= 7 THEN '4 - 7 ngày'
                WHEN ({t0} - l.last_p_day) <= 14 THEN '8 - 14 ngày'
                ELSE '15 - 30 ngày'
            END AS per_tier,
            COUNT(*) AS n_hh,
            ROUND(SUM(CASE WHEN f.household_key IS NOT NULL THEN 1 ELSE 0 END)*100.0/COUNT(*), 2) AS p_y1
        FROM all_hh a
        LEFT JOIN last_p l ON a.household_key = l.household_key
        LEFT JOIN fut f ON a.household_key = f.household_key
        GROUP BY 1
        """
        per_res.append(con.execute(q).df())
    return pd.concat(per_res).groupby('per_tier').agg(n=('n_hh', 'mean'), p=('p_y1', 'mean')).reindex([
        '0 - 3 ngày', '4 - 7 ngày', '8 - 14 ngày', '15 - 30 ngày', '> 30 ngày'
    ]).reset_index()


def make_fig_05_perishable():
    d = es.perishable_definition(EDA)
    fresh = d["groups"][d["groups"]["fresh"]]
    df_per = _perishable_recency_tiers()

    fig, (axA, ax1) = plt.subplots(1, 2, figsize=(14.5, 5.2), constrained_layout=True,
                                   gridspec_kw={"width_ratios": [1, 1.35]})

    # ---- Panel A: definition
    y = np.arange(len(fresh))[::-1]
    axA.barh(y, fresh["revenue_pct"], color='#0d9488', height=0.62, zorder=2)
    xmax = fresh["revenue_pct"].max() * 1.3
    for yi, v in zip(y, fresh["revenue_pct"]):
        axA.text(v + xmax * 0.02, yi, f'{v:.1f}%', va='center', fontsize=11, fontweight='bold', color='#1e293b')
    axA.set_yticks(y)
    axA.set_yticklabels(fresh.index, fontsize=11.5)
    axA.set_xlim(0, xmax)
    axA.set_xlabel('% tổng doanh thu', fontsize=11, fontweight='bold')
    axA.set_title(f'A. Hàng tươi sống: 7 nhóm, {d["fresh_revenue_pct"]:.1f}% doanh thu', fontsize=13,
                  fontweight='bold', loc='left', pad=12)
    axA.grid(True, axis='x', linestyle='--', alpha=0.35, zorder=0)
    axA.grid(False, axis='y')
    for s in ['top', 'right']:
        axA.spines[s].set_visible(False)
    axA.text(0, -1.35, 'Không tính: đồ đông lạnh, đồ hộp, đồ khô, hoá mỹ phẩm, xăng',
             fontsize=10.5, style='italic', color='#475569', transform=axA.transData)
    axA.set_ylim(-1.6, len(fresh) - 0.4)

    # ---- Panel B: P(Y=1) by days since last fresh-food purchase (original style)
    x = np.arange(len(df_per))
    bars = ax1.bar(x, df_per['n'], 0.45, color='#cbd5e1', edgecolor='#94a3b8', linewidth=1.2,
                   label='Số hộ gia đình (trục trái)', zorder=2)
    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, h + 15, f'{int(round(h)):,} hộ',
                 ha='center', va='bottom', fontsize=9.5, fontweight='bold', color='#475569', zorder=6)
    ax1.set_ylabel('Số lượng hộ gia đình (hộ)', fontsize=11, fontweight='bold', color='#475569')
    ax1.set_xlabel('Số ngày kể từ lần gần nhất mua hàng tươi sống', fontsize=11, fontweight='bold', labelpad=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(df_per['per_tier'], fontsize=10.5, fontweight='bold')
    ax1.set_ylim(0, 1400)
    ax1.tick_params(axis='y', labelcolor='#475569')
    ax1.grid(True, linestyle='--', alpha=0.35, axis='y')

    ax2 = ax1.twinx()
    ax2.axhline(BASE_RATE, color='#ea580c', linestyle='--', linewidth=1.6,
                label=f'Tỷ lệ cơ sở toàn mẫu ({BASE_RATE:.1f}%)', zorder=3)
    ax2.plot(x, df_per['p'], color=P_COLOR, linewidth=2.6, marker='o', markersize=8.0,
             label='Tỷ lệ mua P(Y=1) (trục phải)', zorder=4)
    for xp, yp in zip(x, df_per['p']):
        y_off = 8 if yp >= BASE_RATE else -16
        v_align = 'bottom' if yp >= BASE_RATE else 'top'
        ax2.annotate(f'{yp:.1f}%', (xp, yp), textcoords='offset points', xytext=(0, y_off),
                     ha='center', va=v_align, fontsize=10.0, fontweight='bold', color=P_COLOR, zorder=6)
    ax2.set_ylabel('Xác suất mua hàng P(Y=1) (%)', fontsize=11, fontweight='bold', color=P_COLOR)
    ax2.set_ylim(0, 112)
    ax2.tick_params(axis='y', labelcolor=P_COLOR)

    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc='upper right', frameon=True, facecolor='white', framealpha=0.95, fontsize=9.5)
    ax1.set_title('B. Tỷ lệ mua theo số ngày chưa mua hàng tươi sống', fontsize=13, fontweight='bold', loc='left', pad=12)

    plt.savefig(FIG_DIR / '05_p_y1_perishable_recency.png', dpi=180, bbox_inches='tight')
    plt.close()
    logger.info(f"05_p_y1_perishable_recency.png (fresh revenue {d['fresh_revenue_pct']:.1f}%, "
                f"tiers {df_per['p'].round(1).tolist()})")


# ==============================================================================
# 5. 12_campaign_coupon_combined.png
# ==============================================================================
def make_fig_12_campaign():
    c = es.campaign_by_type(EDA)
    cp = es.coupon_redemption_groups(EDA)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), constrained_layout=True)
    _bar_line_panel(ax1, ['Không có\nchiến dịch', 'Loại C', 'Loại B', 'Loại A'], c['n'].to_numpy(), c['p'].to_numpy(),
                    'A. Chiến dịch tiếp thị kích hoạt tại t_0', 'o', 2700, (20, 116), 'upper left')
    _bar_line_panel(ax2, ['0 lần', '1 - 2 lần', '≥ 3 lần'], cp['n'].to_numpy(), cp['p'].to_numpy(),
                    'B. Lịch sử đổi coupon trong 180 ngày', 's', 3100, (25, 118), 'upper right')
    plt.savefig(FIG_DIR / '12_campaign_coupon_combined.png', dpi=180, bbox_inches='tight')
    plt.close()
    logger.info("12_campaign_coupon_combined.png")


# ==============================================================================
# 6. 13_loyalty_demographics_combined.png
# ==============================================================================
def make_fig_13_loyalty():
    lo = es.store_loyalty_groups(EDA)
    de = es.household_size_groups(EDA)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), constrained_layout=True)
    _bar_line_panel(ax1, ['Không mua', 'Tập trung cao', 'Trung bình', 'Phân tán'], lo['n'].to_numpy(), lo['p'].to_numpy(),
                    'A. Tỷ trọng chi tiêu tại cửa hàng chính', 'o', 1750, (0, 112), 'upper left')
    _bar_line_panel(ax2, ['1 - 2 người', '3 - 4 người', '≥ 5 người', 'UNKNOWN'], de['n'].to_numpy(), de['p'].to_numpy(),
                    'B. Phân nhóm nhân khẩu học', 's', 2400, (20, 115), 'upper left', highlight_last=True)
    plt.savefig(FIG_DIR / '13_loyalty_demographics_combined.png', dpi=180, bbox_inches='tight')
    plt.close()
    logger.info("13_loyalty_demographics_combined.png")


# ==============================================================================
# 7. 22_rfm_customer_segmentation.png
#    (A) RFM heatmap: R-bin x F-bin, colour = % of revenue, text = households and segment mix
#    (B) share of households vs share of revenue per segment
# ==============================================================================
RFM_SHORT = {"VIP": "VIP", "Khách thân thiết": "Thân thiết", "Khách tiềm năng": "Tiềm năng",
             "Nguy cơ rời bỏ": "Nguy cơ rời bỏ", "Khách ngủ đông": "Ngủ đông", "Khách vãng lai": "Vãng lai"}


def _vn_num(x, digits=0):
    """Vietnamese number format: 1.079 / 72,6"""
    s = f"{x:,.{digits}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def make_fig_22_rfm():
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    grid = es.rfm_grid(EDA)
    seg = es.rfm_segments(EDA)
    r_labels, f_labels = es.RFM_R_BINS[1], es.RFM_F_BINS[1][::-1]  # F: high at the top

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(16.5, 5.8), constrained_layout=True,
                                   gridspec_kw={"width_ratios": [1.5, 1]})

    # ---- Panel A: heatmap
    rev = np.zeros((len(f_labels), len(r_labels)))
    for _, c in grid.iterrows():
        rev[f_labels.index(c["F_bin"]), r_labels.index(c["R_bin"])] = c["revenue_pct"]
    cmap = LinearSegmentedColormap.from_list("blue", ["#e8f1fd", "#84b9f3", "#2370cd", "#0e3d7e"])
    norm = LogNorm(vmin=0.5, vmax=80)  # log scale: one cell holds most of the revenue
    axA.imshow(rev, cmap=cmap, norm=norm, aspect="auto")
    for _, c in grid.iterrows():
        i, j = f_labels.index(c["F_bin"]), r_labels.index(c["R_bin"])
        dark = norm(c["revenue_pct"]) > 0.55
        mix = sorted(c["segments"].items(), key=lambda kv: -kv[1])
        mix_txt = "\n".join(f"{RFM_SHORT[k]} {_vn_num(v)}" for k, v in mix if v > 0)
        axA.text(j, i - 0.2, f"{_vn_num(c['households'])} hộ · {_vn_num(c['revenue_pct'], 1)}% DT", ha="center",
                 va="center", fontsize=12.5, fontweight="bold", color="white" if dark else "#0f172a")
        axA.text(j, i + 0.17, mix_txt, ha="center", va="center", fontsize=10.5, linespacing=1.2,
                 color="#e2e8f0" if dark else "#334155")
    axA.set_xticks(range(len(r_labels)))
    axA.set_xticklabels(r_labels, fontsize=12.5, fontweight="bold")
    axA.set_yticks(range(len(f_labels)))
    axA.set_yticklabels(f_labels, fontsize=12.5, fontweight="bold")
    axA.set_xlabel("R: số ngày từ lần mua cuối (bên trái là vừa mua)", fontsize=12.5, fontweight="bold")
    axA.set_ylabel("F: số chuyến trong 2 năm", fontsize=12.5, fontweight="bold")
    axA.set_xticks(np.arange(-0.5, len(r_labels)), minor=True)
    axA.set_yticks(np.arange(-0.5, len(f_labels)), minor=True)
    axA.grid(which="minor", color="white", linewidth=3, linestyle="-")
    axA.grid(which="major", visible=False)
    axA.tick_params(which="both", length=0)
    for s in axA.spines.values():
        s.set_visible(False)
    axA.set_title("A. Số hộ và % doanh thu (DT) theo R và F; màu càng đậm, doanh thu càng lớn",
                  fontsize=13, fontweight="bold", loc="left", pad=10)
    axA.text(0, -0.12, "Cùng ô R–F, nhóm còn tách theo M: VIP cần M ≥ 4.500 USD; Nguy cơ rời bỏ cần M ≥ 2.500 USD.",
             transform=axA.transAxes, fontsize=10.5, color="#475569", va="top")

    # ---- Panel B: households vs revenue per segment
    y = np.arange(len(seg))
    h = 0.38
    axB.barh(y - h / 2, seg["hh_pct"], h, color="#cbd5e1", label="Tỷ lệ số hộ", zorder=3)
    axB.barh(y + h / 2, seg["revenue_pct"], h, color="#2370cd", label="Tỷ lệ doanh thu", zorder=3)
    for yi, (a, b) in enumerate(zip(seg["hh_pct"], seg["revenue_pct"])):
        axB.text(a + 0.8, yi - h / 2, f"{_vn_num(a, 1)}%", va="center", fontsize=12, color="#475569")
        axB.text(b + 0.8, yi + h / 2, f"{_vn_num(b, 1)}%", va="center", fontsize=12, fontweight="bold", color="#1e293b")
    axB.set_ylim(len(seg) - 0.5, -0.5)
    axB.set_yticks(y)
    axB.set_yticklabels([f"{k}\n{_vn_num(v)} hộ" for k, v in seg["households"].items()], fontsize=12)
    axB.set_xlim(0, 70)
    axB.set_xlabel("Tỷ lệ (%)", fontsize=12.5, fontweight="bold")
    axB.legend(frameon=True, facecolor="white", loc="lower right", fontsize=11.5)
    axB.grid(True, linestyle="--", alpha=0.4, axis="x", zorder=0)
    axB.grid(False, axis="y")
    for s in ["top", "right"]:
        axB.spines[s].set_visible(False)
    axB.set_title("B. Tỷ lệ số hộ và doanh thu của 6 nhóm", fontsize=13, fontweight="bold", loc="left", pad=10)

    plt.savefig(FIG_DIR / '22_rfm_customer_segmentation.png', dpi=180, bbox_inches='tight')
    plt.close()
    logger.info("22_rfm_customer_segmentation.png")


# ==============================================================================
# 8. 19_clv_pareto_distribution.png
# ==============================================================================
def make_fig_19_pareto():
    hh_spend = baskets.groupby('household_key')['basket_spend'].sum().reset_index()
    hh_clv = hh_spend.sort_values(by='basket_spend', ascending=False).reset_index(drop=True)
    hh_clv['cum_spend'] = hh_clv['basket_spend'].cumsum()
    hh_clv['cum_spend_pct'] = hh_clv['cum_spend'] / hh_clv['basket_spend'].sum() * 100
    hh_clv['cum_hh_pct'] = (hh_clv.index + 1) / len(hh_clv) * 100

    top20_spend_pct = hh_clv.iloc[int(len(hh_clv) * 0.2) - 1]['cum_spend_pct']
    hh_for_80 = float(hh_clv.loc[hh_clv['cum_spend_pct'] >= 80.0, 'cum_hh_pct'].iloc[0])

    fig, ax = plt.subplots(figsize=(9.2, 5.2), constrained_layout=True)
    ax.plot(hh_clv['cum_hh_pct'], hh_clv['cum_spend_pct'], color='#1f77b4', linewidth=3.0, label='Đường cong doanh thu thực tế', zorder=3)
    ax.plot([0, 100], [0, 100], color='gray', linestyle='--', linewidth=1.5, label='Đường phân bổ đồng đều', zorder=2)
    ax.fill_between(hh_clv['cum_hh_pct'], hh_clv['cum_spend_pct'], hh_clv['cum_hh_pct'], color='#1f77b4', alpha=0.15)

    # Markers for key thresholds
    ax.scatter([20, hh_for_80], [top20_spend_pct, 80.0], color='#d62728', s=100, zorder=6)

    # Reference dotted lines
    ax.plot([20, 20], [0, top20_spend_pct], color='#d62728', linestyle=':', lw=1.2, zorder=2)
    ax.plot([0, 20], [top20_spend_pct, top20_spend_pct], color='#d62728', linestyle=':', lw=1.2, zorder=2)

    ax.plot([hh_for_80, hh_for_80], [0, 80.0], color='#d62728', linestyle=':', lw=1.2, zorder=2)
    ax.plot([0, hh_for_80], [80.0, 80.0], color='#d62728', linestyle=':', lw=1.2, zorder=2)

    # Clean callout boxes offset with white backgrounds so lines never cut through
    ax.annotate(f'Top 20% hộ → {top20_spend_pct:.1f}% DT',
                xy=(20, top20_spend_pct), xytext=(32, top20_spend_pct - 10),
                arrowprops=dict(arrowstyle='->', lw=1.6, color='#d62728'),
                fontweight='bold', fontsize=10.5,
                bbox=dict(boxstyle='round,pad=0.35', facecolor='white', edgecolor='#d62728', lw=1.3, zorder=10))

    ax.annotate(f'{hh_for_80:.0f}% hộ đạt 80% DT',
                xy=(hh_for_80, 80.0), xytext=(hh_for_80 + 12, 75),
                arrowprops=dict(arrowstyle='->', lw=1.6, color='#d62728'),
                fontweight='bold', fontsize=10.5,
                bbox=dict(boxstyle='round,pad=0.35', facecolor='white', edgecolor='#d62728', lw=1.3, zorder=10))

    ax.set_xlabel('Tỷ lệ tích lũy hộ gia đình (%)', fontweight='bold', fontsize=11)
    ax.set_ylabel('Tỷ lệ tích lũy doanh thu (%)', fontweight='bold', fontsize=11)
    ax.set_title('Đường cong Lorenz và mức độ tập trung doanh thu', pad=12, fontsize=13, fontweight='bold')
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(loc='lower right', frameon=True, facecolor='white', framealpha=0.95, fontsize=10.5)

    plt.savefig(FIG_DIR / '19_clv_pareto_distribution.png', dpi=180, bbox_inches='tight')
    plt.close()
    logger.info("19_clv_pareto_distribution.png")


# ==============================================================================
# 9. 26_demographics_family_basket_spend.png
# ==============================================================================
def make_fig_26_demographics():
    q_size = """
    SELECT 
        d.classification_4 AS hh_size,
        COUNT(DISTINCT t.household_key) AS hh_count,
        SUM(t.SALES_VALUE) / COUNT(DISTINCT t.household_key) AS spend_per_hh,
        SUM(t.SALES_VALUE) / COUNT(DISTINCT t.BASKET_ID) AS aov
    FROM df_trans t
    JOIN df_demo d ON t.household_key = d.household_key
    WHERE t.SALES_VALUE > 0
    GROUP BY 1
    ORDER BY CASE hh_size WHEN '1' THEN 1 WHEN '2' THEN 2 WHEN '3' THEN 3 WHEN '4' THEN 4 ELSE 5 END;
    """
    df_s = con.execute(q_size).df()

    q_kids = """
    SELECT 
        d.KID_CATEGORY_DESC AS kid_cat,
        COUNT(DISTINCT t.household_key) AS hh_count,
        SUM(t.SALES_VALUE) / COUNT(DISTINCT t.household_key) AS spend_per_hh,
        SUM(t.SALES_VALUE) / COUNT(DISTINCT t.BASKET_ID) AS aov
    FROM df_trans t
    JOIN df_demo d ON t.household_key = d.household_key
    WHERE t.SALES_VALUE > 0
    GROUP BY 1
    ORDER BY CASE kid_cat WHEN 'None/Unknown' THEN 1 WHEN '1' THEN 2 WHEN '2' THEN 3 ELSE 4 END;
    """
    df_k = con.execute(q_kids).df()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.8), constrained_layout=True)

    # Panel A: HH Size
    size_labels = [f"{s} người" if s != '5+' else "≥ 5 người" for s in df_s['hh_size']]
    bars1 = ax1.bar(size_labels, df_s['aov'], color='#3182bd', width=0.52, edgecolor='#08519c', lw=1.2, zorder=3)
    ax1.set_ylabel("Giá trị giỏ hàng AOV ($ USD)", fontsize=10.5, fontweight='bold')
    ax1.set_title("A. AOV theo Quy mô hộ gia đình", fontsize=12, fontweight='bold', pad=10)
    ax1.grid(True, linestyle='--', alpha=0.5, axis='y')
    ax1.set_ylim(0, 56)
    for b in bars1:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width()/2, h + 1.2, f"${h:.1f}",
                 ha='center', va='bottom', fontsize=10.5, fontweight='bold', color='#08519c',
                 bbox=dict(boxstyle='square,pad=0.15', facecolor='white', edgecolor='none', alpha=0.9))

    # Panel B: Kids Category
    kid_labels = ['Không có', '1 trẻ', '2 trẻ', '≥ 3 trẻ']
    bars2 = ax2.bar(kid_labels, df_k['aov'], color='#d95f02', width=0.52, edgecolor='#8c2d04', lw=1.2, zorder=3)
    ax2.set_ylabel("Giá trị giỏ hàng AOV ($ USD)", fontsize=10.5, fontweight='bold')
    ax2.set_title("B. AOV theo Số lượng trẻ em", fontsize=12, fontweight='bold', pad=10)
    ax2.grid(True, linestyle='--', alpha=0.5, axis='y')
    ax2.set_ylim(0, 56)
    for b in bars2:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width()/2, h + 1.2, f"${h:.1f}",
                 ha='center', va='bottom', fontsize=10.5, fontweight='bold', color='#8c2d04',
                 bbox=dict(boxstyle='square,pad=0.15', facecolor='white', edgecolor='none', alpha=0.9))

    plt.savefig(FIG_DIR / '26_demographics_family_basket_spend.png', dpi=180, bbox_inches='tight')
    plt.close()
    logger.info("26_demographics_family_basket_spend.png")


# ==============================================================================
# 10. 23_department_performance_matrix.png
# ==============================================================================
def make_fig_23_dept_matrix():
    q_dept = """
    WITH dept_trans AS (
        SELECT 
            p.DEPARTMENT,
            t.BASKET_ID,
            t.SALES_VALUE
        FROM df_trans t
        JOIN df_prod p ON t.PRODUCT_ID = p.PRODUCT_ID
        WHERE t.SALES_VALUE > 0
    ),
    tot_b AS (
        SELECT COUNT(DISTINCT BASKET_ID) AS n_baskets FROM df_trans WHERE SALES_VALUE > 0
    )
    SELECT 
        d.DEPARTMENT,
        COUNT(DISTINCT d.BASKET_ID) * 100.0 / (SELECT n_baskets FROM tot_b) AS penetration_pct,
        SUM(d.SALES_VALUE) / 1e3 AS revenue_k,
        SUM(d.SALES_VALUE) * 100.0 / (SELECT SUM(SALES_VALUE) FROM df_trans WHERE SALES_VALUE > 0) AS rev_share_pct,
        SUM(d.SALES_VALUE) / COUNT(DISTINCT d.BASKET_ID) AS dept_aov
    FROM dept_trans d
    GROUP BY d.DEPARTMENT
    ORDER BY revenue_k DESC
    LIMIT 8;
    """
    df_d = con.execute(q_dept).df()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.8), constrained_layout=True)

    y_pos = np.arange(len(df_d))
    b1 = ax1.barh(y_pos - 0.2, df_d['rev_share_pct'], height=0.38, color='#2b5c8f', label='Tỷ trọng Doanh thu', zorder=3)
    b2 = ax1.barh(y_pos + 0.2, df_d['penetration_pct'], height=0.38, color='#31a354', label='Độ phủ Giỏ hàng', zorder=3)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(df_d['DEPARTMENT'], fontsize=10, fontweight='bold')
    ax1.invert_yaxis()
    ax1.set_xlim(0, 95)
    ax1.set_xlabel("Tỷ lệ (%)", fontsize=10.5, fontweight='bold')
    ax1.set_title("A. Doanh thu vs Độ phủ giỏ hàng", fontsize=12, fontweight='bold', pad=10)
    ax1.legend(loc='lower right', fontsize=9.5, frameon=True, facecolor='white')
    ax1.grid(True, linestyle='--', alpha=0.5, axis='x')

    for bar in b1:
        w = bar.get_width()
        ax1.text(w + 1.2, bar.get_y() + bar.get_height()/2, f"{w:.1f}%", va='center',
                 fontsize=8.8, fontweight='bold', color='#2b5c8f',
                 bbox=dict(boxstyle='square,pad=0.12', facecolor='white', edgecolor='none', alpha=0.9))
    for bar in b2:
        w = bar.get_width()
        ax1.text(w + 1.2, bar.get_y() + bar.get_height()/2, f"{w:.1f}%", va='center',
                 fontsize=8.8, fontweight='bold', color='#31a354',
                 bbox=dict(boxstyle='square,pad=0.12', facecolor='white', edgecolor='none', alpha=0.9))

    bars = ax2.bar(df_d['DEPARTMENT'], df_d['dept_aov'], color='#d95f02', width=0.55, edgecolor='#8c2d04', lw=1.1, zorder=3)
    ax2.set_xticks(range(len(df_d)))
    ax2.set_xticklabels(df_d['DEPARTMENT'], rotation=35, ha='right', fontsize=9.5, fontweight='bold')
    ax2.set_ylabel("Chi tiêu trung bình mỗi chuyến ($ USD)", fontsize=10.5, fontweight='bold')
    ax2.set_title("B. Giá trị giỏ ngành hàng", fontsize=12, fontweight='bold', pad=10)
    ax2.grid(True, linestyle='--', alpha=0.5, axis='y')
    for b in bars:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width()/2, h + 0.5, f"${h:.1f}", ha='center', va='bottom',
                 fontsize=9.5, fontweight='bold', color='#8c2d04',
                 bbox=dict(boxstyle='square,pad=0.15', facecolor='white', edgecolor='none', alpha=0.9))
    ax2.set_ylim(0, 32)

    plt.savefig(FIG_DIR / '23_department_performance_matrix.png', dpi=180, bbox_inches='tight')
    plt.close()
    logger.info("23_department_performance_matrix.png")


# ==============================================================================
# 11. 24_basket_category_breadth_aov.png
# ==============================================================================
def make_fig_24_breadth_aov():
    q_b = """
    WITH b_dept AS (
        SELECT 
            t.BASKET_ID,
            SUM(t.SALES_VALUE) AS basket_spend,
            COUNT(DISTINCT p.DEPARTMENT) AS num_depts
        FROM df_trans t
        JOIN df_prod p ON t.PRODUCT_ID = p.PRODUCT_ID
        WHERE t.SALES_VALUE > 0
        GROUP BY t.BASKET_ID
    )
    SELECT 
        CASE 
            WHEN num_depts = 1 THEN '1 ngành'
            WHEN num_depts = 2 THEN '2 ngành'
            WHEN num_depts <= 4 THEN '3 - 4 ngành'
            WHEN num_depts <= 7 THEN '5 - 7 ngành'
            ELSE '≥ 8 ngành'
        END AS dept_tier,
        COUNT(*) * 100.0 / (SELECT COUNT(*) FROM b_dept) AS basket_share_pct,
        AVG(basket_spend) AS avg_aov,
        SUM(basket_spend) * 100.0 / (SELECT SUM(basket_spend) FROM b_dept) AS spend_share_pct
    FROM b_dept
    GROUP BY 1
    ORDER BY avg_aov ASC;
    """
    df_b = con.execute(q_b).df()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.8), constrained_layout=True)
    x = np.arange(len(df_b))

    # Panel A: AOV bars
    color_aov = '#d95f02'
    bars1 = ax1.bar(x, df_b['avg_aov'], width=0.52, color=color_aov, edgecolor='#8c2d04', lw=1.2, zorder=3)
    ax1.set_ylabel("Giá trị giỏ hàng AOV ($ USD)", fontsize=10.5, fontweight='bold', color=color_aov)
    ax1.set_xticks(x)
    ax1.set_xticklabels(df_b['dept_tier'], fontsize=9.5, fontweight='bold')
    ax1.set_title("A. Giá trị giỏ hàng AOV theo số ngành", fontsize=12, fontweight='bold', pad=10)
    ax1.set_ylim(0, 175)
    ax1.grid(True, linestyle='--', alpha=0.5, axis='y')

    for b in bars1:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width()/2, h + 2.5, f"${h:.1f}", ha='center', va='bottom',
                 fontsize=10.0, fontweight='bold', color=color_aov,
                 bbox=dict(boxstyle='square,pad=0.15', facecolor='white', edgecolor='none', alpha=0.95))

    # Panel B: Grouped bars for Spend Share vs Basket Share
    width = 0.38
    b_spend = ax2.bar(x - width/2, df_b['spend_share_pct'], width=width, color='#2b5c8f', label='Tỷ trọng Doanh thu', zorder=3)
    b_basket = ax2.bar(x + width/2, df_b['basket_share_pct'], width=width, color='#31a354', label='Tỷ trọng Giỏ hàng', zorder=3)
    ax2.set_ylabel("Tỷ lệ (%)", fontsize=10.5, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(df_b['dept_tier'], fontsize=9.5, fontweight='bold')
    ax2.set_title("B. Cơ cấu doanh thu và giỏ hàng", fontsize=12, fontweight='bold', pad=10)
    ax2.set_ylim(0, 52)
    ax2.grid(True, linestyle='--', alpha=0.5, axis='y')
    ax2.legend(loc='upper right', fontsize=9.5, frameon=True, facecolor='white')

    for b in b_spend:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width()/2, h + 1.0, f"{h:.1f}%", ha='center', va='bottom',
                 fontsize=9.0, fontweight='bold', color='#2b5c8f',
                 bbox=dict(boxstyle='square,pad=0.15', facecolor='white', edgecolor='none', alpha=0.95))
    for b in b_basket:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width()/2, h + 1.0, f"{h:.1f}%", ha='center', va='bottom',
                 fontsize=9.0, fontweight='bold', color='#31a354',
                 bbox=dict(boxstyle='square,pad=0.15', facecolor='white', edgecolor='none', alpha=0.95))

    plt.savefig(FIG_DIR / '24_basket_category_breadth_aov.png', dpi=180, bbox_inches='tight')
    plt.close()
    logger.info("24_basket_category_breadth_aov.png")


# ==============================================================================
# 12. 25_private_label_by_department.png
# ==============================================================================
def make_fig_25_pl():
    q_pl = """
    SELECT 
        p.DEPARTMENT,
        SUM(CASE WHEN p.BRAND = 'Private' THEN t.SALES_VALUE ELSE 0 END) * 100.0 / SUM(t.SALES_VALUE) AS pl_spend_pct,
        SUM(CASE WHEN p.BRAND = 'Private' THEN t.QUANTITY ELSE 0 END) * 100.0 / SUM(t.QUANTITY) AS pl_units_pct
    FROM df_trans t
    JOIN df_prod p ON t.PRODUCT_ID = p.PRODUCT_ID
    WHERE t.SALES_VALUE > 0 AND p.DEPARTMENT IN ('PASTRY', 'GROCERY', 'DELI', 'MEAT-PCKGD', 'PRODUCE', 'DRUG GM', 'MEAT')
    GROUP BY p.DEPARTMENT
    ORDER BY pl_spend_pct DESC;
    """
    df_pl = con.execute(q_pl).df()

    fig, ax = plt.subplots(figsize=(9.8, 4.8), constrained_layout=True)
    y = np.arange(len(df_pl))
    height = 0.36

    b1 = ax.barh(y - height/2, df_pl['pl_spend_pct'], height, label='Tỷ trọng Doanh thu (%)', color='#d95f02', alpha=0.92, zorder=3)
    b2 = ax.barh(y + height/2, df_pl['pl_units_pct'], height, label='Tỷ trọng Sản lượng (%)', color='#2b5c8f', alpha=0.92, zorder=3)

    ax.set_yticks(y)
    ax.set_yticklabels(df_pl['DEPARTMENT'], fontsize=10.5, fontweight='bold')
    ax.invert_yaxis()
    ax.set_xlim(0, 68)
    ax.set_xlabel("Tỷ trọng của Nhãn hàng riêng trong ngành (%)", fontsize=10.5, fontweight='bold')
    ax.set_title("Tỷ trọng nhãn hàng riêng theo ngành hàng", fontsize=13, fontweight='bold', pad=12)
    ax.legend(loc='lower right', fontsize=10, frameon=True, facecolor='white')
    ax.grid(True, linestyle='--', alpha=0.5, axis='x')

    for bar in b1:
        w = bar.get_width()
        ax.text(w + 1.2, bar.get_y() + bar.get_height()/2, f"{w:.1f}%", va='center',
                fontsize=9.5, fontweight='bold', color='#d95f02',
                bbox=dict(boxstyle='square,pad=0.15', facecolor='white', edgecolor='none', alpha=0.9))
    for bar in b2:
        w = bar.get_width()
        ax.text(w + 1.2, bar.get_y() + bar.get_height()/2, f"{w:.1f}%", va='center',
                fontsize=9.5, fontweight='bold', color='#2b5c8f',
                bbox=dict(boxstyle='square,pad=0.15', facecolor='white', edgecolor='none', alpha=0.9))

    plt.savefig(FIG_DIR / '25_private_label_by_department.png', dpi=180, bbox_inches='tight')
    plt.close()
    logger.info("25_private_label_by_department.png")


# ==============================================================================
# 13. 20_markdown_vs_coupon_spend.png
# ==============================================================================
def make_fig_20_discount():
    total_retail_disc = abs(df_trans['RETAIL_DISC'].sum())
    total_coupon_disc = abs(df_trans['COUPON_DISC'].sum())
    ratio_markdown_coupon = total_retail_disc / total_coupon_disc

    baskets_with_retail = (baskets['retail_discount'] < 0).mean() * 100
    baskets_with_coupon = (baskets['coupon_discount'] < 0).mean() * 100

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.8), constrained_layout=True)

    categories = ['Giảm giá tại quầy', 'Phiếu coupon']
    disc_values = [total_retail_disc / 1e6, total_coupon_disc / 1e6]
    colors = ['#e6550d', '#31a354']

    bars1 = ax1.bar(categories, disc_values, color=colors, edgecolor='black', width=0.45, zorder=3)
    ax1.set_ylabel('Tổng ngân sách giảm giá (Triệu USD)', fontweight='bold', fontsize=10.5)
    ax1.set_title('A. Quy mô ngân sách chiết khấu', fontweight='bold', fontsize=12, pad=10)
    ax1.set_ylim(0, 1.85)
    ax1.grid(True, linestyle='--', alpha=0.5, axis='y')
    ax1.text(0, disc_values[0] + 0.05, f'${disc_values[0]:.2f}M', ha='center', fontweight='bold', fontsize=11,
             bbox=dict(boxstyle='square,pad=0.15', facecolor='white', edgecolor='none', alpha=0.9))
    ax1.text(1, disc_values[1] + 0.05, f'${disc_values[1]*1000:.1f}K', ha='center', fontweight='bold', fontsize=11,
             bbox=dict(boxstyle='square,pad=0.15', facecolor='white', edgecolor='none', alpha=0.9))

    cov_values = [baskets_with_retail, baskets_with_coupon]
    bars2 = ax2.bar(categories, cov_values, color=colors, edgecolor='black', width=0.45, zorder=3)
    ax2.set_ylabel('Tỷ lệ giỏ hàng áp dụng (%)', fontweight='bold', fontsize=10.5)
    ax2.set_title('B. Tỷ lệ giỏ hàng áp dụng', fontweight='bold', fontsize=12, pad=10)
    ax2.set_ylim(0, 108)
    ax2.grid(True, linestyle='--', alpha=0.5, axis='y')
    ax2.text(0, cov_values[0] + 2.5, f'{cov_values[0]:.1f}%', ha='center', fontweight='bold', fontsize=11,
             bbox=dict(boxstyle='square,pad=0.15', facecolor='white', edgecolor='none', alpha=0.9))
    ax2.text(1, cov_values[1] + 2.5, f'{cov_values[1]:.1f}%', ha='center', fontweight='bold', fontsize=11,
             bbox=dict(boxstyle='square,pad=0.15', facecolor='white', edgecolor='none', alpha=0.9))

    plt.savefig(FIG_DIR / '20_markdown_vs_coupon_spend.png', dpi=180, bbox_inches='tight')
    plt.close()
    logger.info("20_markdown_vs_coupon_spend.png")


# ==============================================================================
# 14. 03_temporal_combined_rhythm.png
# ==============================================================================
def make_fig_03_temporal():
    day_mod = baskets['DAY'] % 7
    day_counts = day_mod.value_counts().sort_index()

    hours = (df_trans.groupby(['household_key', 'BASKET_ID'])['TRANS_TIME'].first() // 100).value_counts().sort_index()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), constrained_layout=True)

    days_labels = [f'Ngày {d}' for d in range(7)]
    days_pcts = (day_counts / len(baskets)) * 100
    bars1 = ax1.bar(days_labels, days_pcts, color='#3182bd', edgecolor='black', width=0.55, zorder=3)
    ax1.axhline(100.0/7, color='gray', linestyle='--', label=f'Đồng đều: {100/7:.1f}%', zorder=2)
    ax1.set_ylabel('Tỷ lệ giỏ hàng (%)', fontweight='bold', fontsize=10.5)
    ax1.set_xlabel('Chu kỳ ngày', fontweight='bold', fontsize=10.5)
    ax1.set_title('A. Tỷ lệ giỏ hàng theo chu kỳ ngày', fontweight='bold', fontsize=12, pad=10)
    ax1.set_ylim(0, 22)
    ax1.grid(True, linestyle='--', alpha=0.5, axis='y')
    ax1.legend(loc='upper left', frameon=True, facecolor='white')

    for bar in bars1:
        h = bar.get_height()
        ax1.annotate(f'{h:.1f}%', xy=(bar.get_x() + bar.get_width()/2, h), xytext=(0, 4),
                     textcoords='offset points', ha='center', va='bottom', fontsize=9.5, fontweight='bold',
                     bbox=dict(boxstyle='square,pad=0.2', facecolor='white', edgecolor='none', alpha=1.0), zorder=6)

    h_x = np.arange(24)
    h_y = [hours.get(h, 0) / len(baskets) * 100 for h in h_x]
    colors_h = ['#d95f02' if 11 <= h <= 18 else '#2b5c8f' for h in h_x]
    bars2 = ax2.bar(h_x, h_y, color=colors_h, edgecolor='black', width=0.7, zorder=3)
    ax2.set_xlabel('Khung giờ trong ngày', fontweight='bold', fontsize=10.5)
    ax2.set_ylabel('Tỷ lệ giỏ hàng (%)', fontweight='bold', fontsize=10.5)
    ax2.set_title('B. Tỷ lệ giỏ hàng theo khung giờ', fontweight='bold', fontsize=12, pad=10)
    ax2.set_xticks(range(0, 24, 2))
    ax2.set_ylim(0, 13)
    ax2.grid(True, linestyle='--', alpha=0.5, axis='y')

    plt.savefig(str(FIG_DIR / '03_temporal_combined_rhythm.png'), dpi=180, bbox_inches='tight')
    plt.close()
    logger.info("03_temporal_combined_rhythm.png")


# ==============================================================================
# 15. 02_basket_spend_distribution.png
# ==============================================================================
def make_fig_02_basket_spend():
    spend_stats = baskets['basket_spend'].describe(percentiles=[0.25, 0.5, 0.75, 0.9])
    data_clipped = baskets['basket_spend'].clip(upper=150)

    fig, ax = plt.subplots(figsize=(9.2, 5.0), constrained_layout=True)
    sns.histplot(data_clipped, bins=60, kde=True, color='#2b5c8f', edgecolor='white', alpha=0.7, ax=ax, zorder=3)

    med_val = spend_stats['50%']
    mean_val = spend_stats['mean']
    p90_val = spend_stats['90%']

    ax.axvline(med_val, color='#d95f02', linestyle='-', linewidth=2.2, label=f"Trung vị: ${med_val:.2f}", zorder=4)
    ax.axvline(mean_val, color='#2ca02c', linestyle='--', linewidth=2.2, label=f"Trung bình: ${mean_val:.2f}", zorder=4)
    ax.axvline(p90_val, color='#7f7f7f', linestyle=':', linewidth=2.2, label=f"Phân vị 90: ${p90_val:.2f}", zorder=4)

    ax.set_title("Phân phối giá trị giỏ hàng thực nghiệm", fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel("Giá trị giỏ hàng (USD)", fontsize=11, fontweight='bold')
    ax.set_ylabel("Số lượng giỏ hàng", fontsize=11, fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(frameon=True, facecolor='white', loc='upper right', fontsize=10.5)

    plt.savefig(FIG_DIR / '02_basket_spend_distribution.png', dpi=180, bbox_inches='tight')
    plt.close()
    logger.info("02_basket_spend_distribution.png")


# ==============================================================================
# DEEP-DIVE FIGURES 27-32 (formerly scripts/generate_deep_dive_figures.py)
# ==============================================================================

# The deep-dive figures were drawn by a separate script with its own (Arial, default-size) style;
# keep that look so the slides do not change appearance.
DEEP_DIVE_RC = {
    'font.sans-serif': ['Arial', 'Segoe UI', 'DejaVu Sans'], 'font.size': 10.0,
    'axes.edgecolor': '#cccccc', 'axes.linewidth': 0.8,
    'grid.color': '#b0b0b0', 'grid.linestyle': '-', 'grid.alpha': 1.0,
}


def _deep_dive_style(fn):
    def wrapper(*args, **kwargs):
        with plt.rc_context(DEEP_DIVE_RC):
            return fn(*args, **kwargs)
    wrapper.__name__ = fn.__name__
    return wrapper


def _vn(n):
    """Vietnamese thousands separator, as on the slides (21.134)."""
    return f"{int(round(n)):,}".replace(",", ".")


@_deep_dive_style
def make_fig_27_panel():
    w = es.weekly_panel(EDA)
    fig, ax1 = plt.subplots(figsize=(11, 4.8), dpi=300)
    ax2 = ax1.twinx()
    color_hh = '#2b5c8f'
    ax1.bar(w.index, w['active_hh'], color=color_hh, alpha=0.35, width=0.8, label='Số hộ hoạt động / tuần (Hộ)')
    ax1.set_xlabel('Tuần quan sát trong dữ liệu (WEEK_NO)', fontsize=11, fontweight='bold', labelpad=8)
    ax1.set_ylabel('Số hộ gia đình phát sinh giao dịch (Hộ)', fontsize=11, fontweight='bold', color=color_hh, labelpad=8)
    ax1.tick_params(axis='y', labelcolor=color_hh)
    ax1.set_ylim(0, 1800)
    color_sales = '#d95f02'
    ax2.plot(w.index, w['total_sales'] / 1000.0, color=color_sales, linewidth=2.4, label='Doanh thu bán lẻ / tuần ($K USD)')
    ax2.set_ylabel('Doanh thu bán lẻ / tuần (Nghìn USD)', fontsize=11, fontweight='bold', color=color_sales, labelpad=8)
    ax2.tick_params(axis='y', labelcolor=color_sales)
    ax2.set_ylim(0, 130)
    ax1.axvspan(1, 10, color='#fee0d2', alpha=0.35)
    ax1.axvspan(11, 20, color='#fff7bc', alpha=0.30)
    ax1.axvspan(21, 102, color='#e5f5e0', alpha=0.20)
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc='upper left', frameon=True, facecolor='white', framealpha=0.95, edgecolor='#cccccc', fontsize=10)
    ax1.grid(True, linestyle='--', alpha=0.35, axis='y')
    fig.tight_layout()
    plt.savefig(FIG_DIR / '27_panel_onboarding_vs_revenue.png', dpi=300)
    plt.close()
    logger.info("27_panel_onboarding_vs_revenue.png")


@_deep_dive_style
def make_fig_28_regularity():
    r = es.regularity_tiers(EDA)
    labels = ['Đều đặn\n(CV ≤ 0.65)', 'Trung gian\n(0.65 < CV ≤ 0.85)', 'Thất thường\n(CV > 0.85)']
    rates = r['p'].to_numpy()
    counts = r['n'].to_numpy()
    colors = ['#2ca02c', '#1f77b4', '#7f7f7f']
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8), dpi=300)
    ax1.bar(labels, rates, color=colors, width=0.52, edgecolor='none', zorder=3)
    ax1.set_xlim(-0.5, 2.5)
    ax1.set_ylim(max(0, min(rates.min(), BASE_RATE) - 12), min(100, rates.max() + 14))
    ax1.set_ylabel(f'Xác suất quay lại P(Y=1) trong {es.HORIZON} ngày (%)', fontsize=10, fontweight='bold')
    ax1.set_title(f'A. Tỷ lệ quay lại {es.HORIZON} ngày theo độ đều đặn', fontsize=10.5, fontweight='bold', pad=10)
    ax1.axhline(BASE_RATE, color='#e41a1c', linestyle='--', linewidth=1.6, zorder=2, label=f'Base rate toàn mẫu: {BASE_RATE:.1f}%')
    ax1.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.95, edgecolor='#cccccc', fontsize=9.5)
    gap = rates[0] - rates[2]
    ax1.text(0, rates[0] + 1.1, f'{rates[0]:.1f}%\n(+{gap:.1f} điểm % vs Thất thường)', ha='center', fontsize=9.5,
             fontweight='bold', color='#1b7837', linespacing=1.2)
    ax1.text(1, rates[1] + 1.0, f'{rates[1]:.1f}%', ha='center', fontsize=10, fontweight='bold', color='#1a1a1a')
    ax1.text(2, rates[2] + 1.0, f'{rates[2]:.1f}%', ha='center', fontsize=10, fontweight='bold', color='#1a1a1a')
    ax1.grid(True, linestyle='--', alpha=0.4, axis='y', zorder=0)
    total = counts.sum()
    bars2 = ax2.bar(labels, counts, color=['#a1d99b', '#9ecae1', '#d9d9d9'], width=0.52, zorder=3)
    ax2.set_ylabel('Số lượng hộ gia đình kiểm định (Hộ)', fontsize=10, fontweight='bold')
    ax2.set_title(f'B. Quy mô mẫu hộ kiểm định tại mốc Day 630 (N = {_vn(total)} hộ)', fontsize=10.5, fontweight='bold', pad=10)
    for bar, c in zip(bars2, counts):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + total * 0.01, f'{_vn(c)} hộ\n({c / total * 100:.1f}%)',
                 ha='center', fontsize=9.5, fontweight='bold', color='#2b5c8f')
    ax2.set_ylim(0, counts.max() * 1.2)
    ax2.grid(True, linestyle='--', alpha=0.4, axis='y', zorder=0)
    fig.tight_layout()
    plt.savefig(FIG_DIR / '28_interpurchase_regularity_predictive.png', dpi=300)
    plt.close()
    logger.info("28_interpurchase_regularity_predictive.png")


@_deep_dive_style
def make_fig_29_gas():
    g = es.gas_baskets(EDA)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8), dpi=300)
    n_only, n_other, n_all = g['gas_only'], g['gas_plus_other'], g['gas_baskets']
    ax1.pie([n_only, n_other],
            labels=[f'Chỉ mua Xăng\n({_vn(n_only)} giỏ - {n_only / n_all * 100:.1f}%)',
                    f'Xăng + Ngành khác\n({_vn(n_other)} giỏ - {n_other / n_all * 100:.1f}%)'],
            startangle=75, colors=['#d95f02', '#1f77b4'], wedgeprops=dict(width=0.42, edgecolor='w', linewidth=2),
            textprops=dict(fontsize=9.5, fontweight='bold'))
    ax1.set_title(f'A. Cơ cấu {_vn(n_all)} giỏ hàng có đổ xăng', fontsize=10.5, fontweight='bold', pad=8)
    comp = g['comp']
    comp_labels = ['Giỏ CHỈ mua xăng\n(Trạm KIOSK-GAS)', 'Giỏ 1 ngành chung\n(Bị xăng kéo lên)', 'Giỏ 1 ngành thực phẩm\n(Không có xăng)']
    x = np.arange(len(comp_labels))
    width = 0.35
    b1 = ax2.bar(x - width/2, comp['mean'], width, label='Chi tiêu Trung bình (Mean)', color='#1f77b4', zorder=3)
    b2 = ax2.bar(x + width/2, comp['median'], width, label='Chi tiêu Trung vị (Median)', color='#7f7f7f', zorder=3)
    ax2.set_ylabel('Giá trị giỏ hàng ($ USD)', fontsize=10, fontweight='bold')
    ax2.set_title('B. Tách xăng giúp định giá đúng giỏ 1 ngành', fontsize=10.5, fontweight='bold', pad=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(comp_labels, fontsize=9, fontweight='bold')
    ax2.legend(loc='upper right', fontsize=9, frameon=True, facecolor='white', framealpha=0.95, edgecolor='#cccccc')
    ax2.set_ylim(0, 32)
    for b, v in zip(b1, comp['mean']):
        ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 0.6, f'${v:.2f}', ha='center', fontsize=9, fontweight='bold', color='#1f77b4')
    for b, v in zip(b2, comp['median']):
        ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 0.6, f'${v:.2f}', ha='center', fontsize=9, fontweight='bold', color='#475569')
    ax2.grid(True, linestyle='--', alpha=0.4, axis='y', zorder=0)
    fig.tight_layout()
    plt.savefig(FIG_DIR / '29_gas_fuel_basket_distortion.png', dpi=300)
    plt.close()
    logger.info("29_gas_fuel_basket_distortion.png")


@_deep_dive_style
def make_fig_30_cross_sell():
    cs = es.cross_sell_pairs(EDA)
    names = ['Mì khô/Pasta → Sốt mì', 'Phô mai → Thịt nguội', 'Giấy vệ sinh → Khăn giấy cuộn']
    short = ['Mì → Sốt mì', 'Phô mai → Thịt nguội', 'Giấy VS → Khăn giấy']
    pairs = [f'{n}\n({_vn(b)} giỏ cùng mua)' for n, b in zip(names, cs['baskets_with_both'])]
    base, cond, lifts = cs['base_pct'].to_numpy(), cs['attach_pct'].to_numpy(), cs['lift'].to_numpy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300)
    y = np.arange(len(pairs))
    height = 0.35
    b_base = ax1.barh(y + height/2, base, height, label='Tỷ lệ nền toàn giỏ (%)', color='#7f7f7f', zorder=3)
    b_cond = ax1.barh(y - height/2, cond, height, label='Tỷ lệ khi mua kèm (%)', color='#2ca02c', zorder=3)
    ax1.set_yticks(y)
    ax1.set_yticklabels(pairs, fontsize=9, fontweight='bold')
    ax1.set_xlabel('Tỷ lệ xuất hiện trong giỏ hàng (%)', fontsize=10, fontweight='bold')
    ax1.set_title('A. Đòn bẩy tỷ lệ đính kèm sản phẩm mua kèm', fontsize=10.5, fontweight='bold', pad=8)
    ax1.legend(loc='upper right', fontsize=8.8, frameon=True, facecolor='white', framealpha=0.95, edgecolor='#cccccc')
    ax1.set_xlim(0, max(cond) * 1.35)
    for b, v in zip(b_base, base):
        ax1.text(b.get_width() + 1, b.get_y() + b.get_height()/2, f'{v:.1f}%', va='center', fontsize=8.5, fontweight='bold', color='#546e7a')
    for b, v in zip(b_cond, cond):
        ax1.text(b.get_width() + 1, b.get_y() + b.get_height()/2, f'{v:.1f}%', va='center', fontsize=9, fontweight='bold', color='#1b5e20')
    ax1.grid(True, linestyle='--', alpha=0.4, axis='x', zorder=0)
    colors_lift = ['#d95f02' if l > 5 else '#1f77b4' for l in lifts]
    bars_lift = ax2.bar(short, lifts, color=colors_lift, width=0.48, zorder=3)
    ax2.set_ylabel('Hệ số đòn bẩy gắn kết (Lift Factor)', fontsize=10, fontweight='bold')
    ax2.set_title('B. Hệ số tăng xác suất khi mua kèm (Lift)', fontsize=10.5, fontweight='bold', pad=8)
    ax2.set_ylim(0, max(lifts) * 1.25)
    for b, l in zip(bars_lift, lifts):
        ax2.text(b.get_x() + b.get_width()/2, b.get_height() + max(lifts) * 0.03, f'Gấp {l:.1f} lần', ha='center',
                 fontsize=9.5, fontweight='bold', color='#d95f02' if l > 5 else '#1f77b4')
    ax2.grid(True, linestyle='--', alpha=0.4, axis='y', zorder=0)
    fig.tight_layout()
    plt.savefig(FIG_DIR / '30_cross_sell_product_affinity_pairs.png', dpi=300)
    plt.close()
    logger.info("30_cross_sell_product_affinity_pairs.png")


@_deep_dive_style
def make_fig_31_markdown():
    md = es.markdown_by_department(EDA)
    depts = ['Tạp hóa\n(GROCERY)', 'Thịt tươi\n(MEAT)', 'Thịt đóng gói\n(MEAT-PCK)', 'Hải sản đóng gói\n(SEAFOOD)', 'Các ngành\nkhác']
    dollars = (md['markdown'] / 1000).to_numpy()
    shares = md['share_pct'].to_numpy()
    total_m = md.attrs['total_markdown'] / 1e6
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300)
    colors_dept = ['#1f77b4', '#d95f02', '#d95f02', '#d95f02', '#7f7f7f']
    bars_d = ax1.bar(depts, dollars, color=colors_dept, width=0.52, zorder=3)
    ax1.set_ylabel('Tổng tiền giảm giá tại quầy ($K USD)', fontsize=10, fontweight='bold')
    ax1.set_title(f'A. Quy mô tiền giảm giá tại quầy (${total_m:.1f}M)', fontsize=10.5, fontweight='bold', pad=8)
    ax1.set_ylim(0, 1000)
    for b, dv, s in zip(bars_d, dollars, shares):
        ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 16, f'${dv:.1f}K\n({s:.1f}%)', ha='center', fontsize=8.5, fontweight='bold')
    ax1.grid(True, linestyle='--', alpha=0.4, axis='y', zorder=0)
    depth = md['depth_pct'].iloc[:4].to_numpy()
    colors_depth = ['#1f77b4', '#d95f02', '#d95f02', '#d95f02']
    bars_rate = ax2.bar(depts[:4], depth, color=colors_depth, width=0.48, zorder=3)
    ax2.set_ylabel('Tỷ lệ giảm giá trên tổng doanh số (%)', fontsize=10, fontweight='bold')
    ax2.set_title('B. Mức giảm giá sâu nhất tập trung ở nhóm thịt/hải sản', fontsize=10.5, fontweight='bold', pad=8)
    ax2.set_ylim(0, 32)
    ax2.axhline(depth[0], color='#7f7f7f', linestyle='--', linewidth=1.4, label=f'Mức bình quân tạp hóa: {depth[0]:.1f}%', zorder=2)
    ax2.legend(loc='upper left', fontsize=8.5, frameon=True, facecolor='white', framealpha=0.95, edgecolor='#cccccc')
    for b, r in zip(bars_rate, depth):
        ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 0.8, f'{r:.1f}%', ha='center', fontsize=9.5, fontweight='bold',
                 color='#d95f02' if r > 20 else '#1f77b4', zorder=6)
    ax2.grid(True, linestyle='--', alpha=0.4, axis='y', zorder=0)
    fig.tight_layout()
    plt.savefig(FIG_DIR / '31_markdown_depth_by_department.png', dpi=300)
    plt.close()
    logger.info("31_markdown_depth_by_department.png")


@_deep_dive_style
def make_fig_32_within_household():
    w = es.within_household_coupon(EDA)
    spends = [w['coupon_mean'], w['no_coupon_mean']]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8), dpi=300)
    types = ['Giỏ có dùng Coupon\n(Trung bình/hộ)', 'Giỏ không dùng Coupon\n(Trung bình/hộ)']
    bars_c = ax1.bar(types, spends, color=['#2ca02c', '#1f77b4'], width=0.45, zorder=3)
    ax1.set_ylabel('Giá trị giỏ hàng trung bình ($ USD)', fontsize=10, fontweight='bold')
    ax1.set_title(f'A. So sánh nội bộ trên {_vn(w["households"])} hộ có cả hai loại giỏ', fontsize=10.5, fontweight='bold', pad=8)
    ax1.set_ylim(0, 80)
    for b, s in zip(bars_c, spends):
        ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 1.5, f'${s:.2f}', ha='center', fontsize=11, fontweight='bold',
                 color='#1b5e20' if s > 40 else '#1f77b4')
    ax1.annotate(f'Gấp {w["ratio"]:.2f} lần\n(+${spends[0] - spends[1]:.2f}/giỏ)', xy=(0.5, 47), xytext=(0.5, 56),
                 ha='center', fontsize=9.5, fontweight='bold', color='#d95f02',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='#fff5eb', edgecolor='#d95f02'))
    ax1.grid(True, linestyle='--', alpha=0.4, axis='y', zorder=0)
    hi, n = w['households_coupon_higher'], w['households']
    ax2.pie([hi, n - hi],
            labels=[f'Hộ có Giỏ Coupon > Không Coupon\n({_vn(hi)} hộ - {hi / n * 100:.1f}%)',
                    f'Hộ ngược lại\n({_vn(n - hi)} hộ - {(n - hi) / n * 100:.1f}%)'],
            startangle=75, colors=['#2ca02c', '#7f7f7f'], wedgeprops=dict(width=0.42, edgecolor='w', linewidth=2),
            textprops=dict(fontsize=9, fontweight='bold'))
    ax2.set_title('B. Tỷ lệ hộ gia đình có giỏ coupon lớn hơn', fontsize=10.5, fontweight='bold', pad=8)
    fig.tight_layout()
    plt.savefig(FIG_DIR / '32_within_household_coupon_basket_lift.png', dpi=300)
    plt.close()
    logger.info("32_within_household_coupon_basket_lift.png")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    _setup()
    for fn in [make_fig_01, make_fig_10, make_fig_11, make_fig_05_perishable, make_fig_12_campaign, make_fig_13_loyalty,
               make_fig_22_rfm, make_fig_19_pareto, make_fig_26_demographics, make_fig_23_dept_matrix,
               make_fig_24_breadth_aov, make_fig_25_pl, make_fig_20_discount, make_fig_03_temporal,
               make_fig_02_basket_spend, make_fig_27_panel, make_fig_28_regularity, make_fig_29_gas,
               make_fig_30_cross_sell, make_fig_31_markdown, make_fig_32_within_household]:
        fn()


if __name__ == '__main__':
    main()

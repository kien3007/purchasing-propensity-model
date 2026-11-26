"""
Production feature set and the extractor that produces it.

SELECTED_FEATURES were chosen by src/experiments/feature_selection.py from the full pool of
104 point-in-time features (27 core + 77 research, see FEATURE_GROUPS):
  - LightGBM trained on all 104 features (train cutoffs, early stopping on validation),
    features ranked by total tree gain;
  - top-k sets compared on the validation cutoffs (mean of 3 seeds): top 75 is the best set
    (val ROC-AUC 0.8716 vs 0.8702 for the 27 core features);
  - confirmed on the 7-fold rolling backtest on BOTH ranking and probability quality
    (ROC-AUC 0.8722 vs 0.8712, better in 6/7 folds; Brier Skill Score 0.3795 vs 0.3780).
    The smaller top-35 set ranked as well but had a worse Brier Skill Score than the core set
    (0.370), so it was not used (docs/reports/experiments/feature_selection_backtest.md).
The OOT test cutoffs were never used for the selection.
"""
from typing import Dict, List

import pandas as pd

from src.config.settings import time_config
from src.data.loader import DataLoader, build_household_category_days, build_household_department_days
from src.features.feature_builder import PointInTimeFeatureExtractor

SELECTED_FEATURES: List[str] = [
    # ranked by tree gain in the selection run (LightGBM on all 104 candidates)
    "active_weeks_12w", "baskets_count_60d", "personal_return_prob_14d", "shopping_days_28d",
    "hist_14d_hit_rate_8w", "days_since_last_basket", "baskets_count_90d", "hist_14d_hit_rate_24w",
    "max_gap_90d", "mean_gap_180d", "non_gas_baskets_count_30d", "classification_3",
    "baskets_count_30d", "gap_iqr_180d", "urgency_ratio", "days_since_last_perishable",
    "baskets_count_180d", "days_since_last_dairy_eggs", "classification_1", "std_basket_spend_90d",
    "min_gap_90d", "n_observed_gaps", "spend_60d", "std_trip_hour_90d",
    "lifetime_trips_per_week", "baskets_count_14d", "std_inter_trip", "spend_14d",
    "days_since_last_produce", "spend_30d", "spend_share_90d_produce", "median_inter_trip",
    "frequency_momentum_30_vs_90", "days_since_first_purchase", "elapsed_vs_max_gap_180d", "cv_inter_trip",
    "spend_7d", "trips_ratio_14_vs_90", "primary_store_mailer_items", "baskets_count_7d",
    "trips_ratio_60_vs_180", "avg_basket_spend_30d", "days_since_last_drug_gm", "days_since_last_primary_store_trip",
    "classification_4", "days_since_last_bakery_deli", "spend_90d", "avg_distinct_items_90d",
    "spend_share_90d_frozen", "classification_2", "perishable_basket_ratio_90d", "primary_store_display_items",
    "last_gap", "spend_180d", "gap_trend_last3_vs_median", "second_last_gap",
    "spend_per_item_90d", "classification_5", "store_loyalty_index", "private_label_share_90d",
    "spend_share_90d_bakery_deli", "days_since_last_frozen", "spend_share_90d_meat_seafood", "avg_departments_per_basket_90d",
    "avg_trip_hour_90d", "spend_share_90d_drug_gm", "median_basket_spend_180d", "spend_trend_30_vs_90",
    "coupon_discount_share_90d", "KID_CATEGORY_DESC", "coupon_basket_ratio_90d", "discount_share_90d",
    "spend_ratio_30_vs_180", "perishable_spend_ratio_90d", "gas_only_trip_ratio_90d",
]


# Short Vietnamese labels (figures, reports, slides)
FEATURE_VI: Dict[str, str] = {
    "active_weeks_12w": "Tỷ lệ tuần có đi chợ (12 tuần)",
    "baskets_count_60d": "Số chuyến 60 ngày",
    "personal_return_prob_14d": "Xác suất quay lại cá nhân",
    "shopping_days_28d": "Số ngày đi chợ (28 ngày)",
    "hist_14d_hit_rate_8w": "Tỷ lệ trúng 14 ngày (8 tuần)",
    "days_since_last_basket": "Số ngày từ chuyến gần nhất",
    "baskets_count_90d": "Số chuyến 90 ngày",
    "hist_14d_hit_rate_24w": "Tỷ lệ trúng 14 ngày (24 tuần)",
    "max_gap_90d": "Khoảng nghỉ dài nhất (90 ngày)",
    "mean_gap_180d": "Khoảng cách TB giữa chuyến (180 ngày)",
    "non_gas_baskets_count_30d": "Số chuyến không phải đổ xăng (30 ngày)",
    "classification_3": "Mức thu nhập",
    "baskets_count_30d": "Số chuyến 30 ngày",
    "gap_iqr_180d": "Độ dao động khoảng cách (180 ngày)",
    "urgency_ratio": "Mức trễ so với nhịp quen",
    "days_since_last_perishable": "Số ngày từ lần mua đồ tươi",
    "baskets_count_180d": "Số chuyến 180 ngày",
    "days_since_last_dairy_eggs": "Số ngày từ lần mua sữa, trứng",
    "classification_1": "Nhóm tuổi",
    "std_basket_spend_90d": "Độ dao động giá trị giỏ (90 ngày)",
    "min_gap_90d": "Khoảng cách ngắn nhất (90 ngày)",
    "n_observed_gaps": "Số khoảng cách đã quan sát",
    "spend_60d": "Chi tiêu 60 ngày",
    "std_trip_hour_90d": "Độ dao động giờ đi chợ",
    "lifetime_trips_per_week": "Số chuyến mỗi tuần (trọn đời)",
    "baskets_count_14d": "Số chuyến 14 ngày",
    "std_inter_trip": "Độ dao động chu kỳ",
    "spend_14d": "Chi tiêu 14 ngày",
    "days_since_last_produce": "Số ngày từ lần mua rau củ",
    "spend_30d": "Chi tiêu 30 ngày",
    "spend_share_90d_produce": "Tỷ trọng chi tiêu rau củ",
    "median_inter_trip": "Chu kỳ đi chợ trung vị",
    "frequency_momentum_30_vs_90": "Gia tốc tần suất 30/90",
    "days_since_first_purchase": "Thâm niên (ngày từ lần mua đầu)",
    "elapsed_vs_max_gap_180d": "Số ngày vắng / khoảng nghỉ dài nhất",
    "cv_inter_trip": "Hệ số biến thiên chu kỳ",
    "spend_7d": "Chi tiêu 7 ngày",
    "trips_ratio_14_vs_90": "Nhịp 14 ngày so với 90 ngày",
    "primary_store_mailer_items": "Tờ rơi tại cửa hàng chính",
    "baskets_count_7d": "Số chuyến 7 ngày",
    "trips_ratio_60_vs_180": "Nhịp 60 ngày so với 180 ngày",
    "avg_basket_spend_30d": "Giá trị giỏ TB (30 ngày)",
    "days_since_last_drug_gm": "Số ngày từ lần mua hoá mỹ phẩm",
    "days_since_last_primary_store_trip": "Số ngày từ lần ghé cửa hàng chính",
    "classification_4": "Số người trong hộ",
    "days_since_last_bakery_deli": "Số ngày từ lần mua bánh, đồ nguội",
    "spend_90d": "Chi tiêu 90 ngày",
    "avg_distinct_items_90d": "Số sản phẩm khác nhau mỗi giỏ",
    "spend_share_90d_frozen": "Tỷ trọng chi tiêu đồ đông lạnh",
    "classification_2": "Tình trạng hôn nhân",
    "perishable_basket_ratio_90d": "Tỷ lệ giỏ có đồ tươi (90 ngày)",
    "primary_store_display_items": "Hàng trưng bày tại cửa hàng chính",
    "last_gap": "Khoảng cách gần nhất",
    "spend_180d": "Chi tiêu 180 ngày",
    "gap_trend_last3_vs_median": "Xu hướng khoảng cách gần đây",
    "second_last_gap": "Khoảng cách kề cuối",
    "spend_per_item_90d": "Giá trung bình mỗi món",
    "classification_5": "Cơ cấu hộ gia đình",
    "store_loyalty_index": "Mức gắn bó cửa hàng chính",
    "private_label_share_90d": "Tỷ trọng nhãn riêng",
    "spend_share_90d_bakery_deli": "Tỷ trọng chi tiêu bánh, đồ nguội",
    "days_since_last_frozen": "Số ngày từ lần mua đồ đông lạnh",
    "spend_share_90d_meat_seafood": "Tỷ trọng chi tiêu thịt, hải sản",
    "avg_departments_per_basket_90d": "Số ngành hàng mỗi giỏ",
    "avg_trip_hour_90d": "Giờ đi chợ trung bình",
    "spend_share_90d_drug_gm": "Tỷ trọng chi tiêu hoá mỹ phẩm",
    "median_basket_spend_180d": "Giá trị giỏ trung vị (180 ngày)",
    "spend_trend_30_vs_90": "Xu hướng chi tiêu 30/90",
    "coupon_discount_share_90d": "Tỷ lệ giảm giá nhờ coupon",
    "KID_CATEGORY_DESC": "Số trẻ em",
    "coupon_basket_ratio_90d": "Tỷ lệ giỏ dùng coupon",
    "discount_share_90d": "Tỷ lệ giảm giá tại quầy",
    "spend_ratio_30_vs_180": "Chi tiêu 30 ngày so với 180 ngày",
    "perishable_spend_ratio_90d": "Tỷ trọng chi tiêu đồ tươi",
    "gas_only_trip_ratio_90d": "Tỷ lệ chuyến chỉ đổ xăng",
}
assert set(FEATURE_VI) == set(SELECTED_FEATURES)


def make_extractor(raw: Dict[str, pd.DataFrame], baskets: pd.DataFrame) -> PointInTimeFeatureExtractor:
    """Extractor that emits the full 104-feature pool (core + every research group, with side tables)."""
    campaigns = raw["campaigns"].merge(raw["campaign_desc"], on="CAMPAIGN", how="inner")
    return PointInTimeFeatureExtractor(
        baskets_df=baskets,
        campaigns_df=campaigns,
        redemptions_df=raw["redemptions"],
        demographics_df=raw["demographics"],
        lookback_days=time_config.observation_window_days,
        household_dept_days_df=build_household_department_days(raw["transactions"], raw["products"]),
        causal_store_week_df=DataLoader.load_causal_store_week(),
        extended_features=True,
        household_category_days_df=build_household_category_days(raw["transactions"], raw["products"]),
    )

# Model-based feature selection on the 186 filtered features (no test data used)

Ranking: Tree Gain, mean of 5 seeds, train cutoffs only. Validation chooses only k: the smallest k within 0.0002 of the best validation ROC-AUC (0.8428). **Chosen k = 75.**

| k | val_lgb_auc | val_lgb_std | val_lr_auc | chosen |
| --- | --- | --- | --- | --- |
| 186 | 0.8428 | 0.0000 | 0.8397 | False |
| 150 | 0.8428 | 0.0001 | 0.8396 | False |
| 120 | 0.8428 | 0.0000 | 0.8398 | False |
| 100 | 0.8427 | 0.0000 | 0.8398 | False |
| 75 | 0.8427 | 0.0001 | 0.8392 | True |
| 50 | 0.8424 | 0.0001 | 0.8391 | False |
| 40 | 0.8422 | 0.0001 | 0.8388 | False |
| 30 | 0.8420 | 0.0000 | 0.8388 | False |
| 20 | 0.8418 | 0.0000 | 0.8389 | False |

## Backtest, folds before the test period (508, 536, 564, 592)

| test_cutoff | auc_all | auc_chosen | bss_all | bss_chosen | delta_auc | ci_low | ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 508 | 0.8521 | 0.8514 | 0.3701 | 0.3681 | -0.0007 | -0.0018 | 0.0002 |
| 536 | 0.8502 | 0.8497 | 0.3656 | 0.3644 | -0.0005 | -0.0017 | 0.0007 |
| 564 | 0.8513 | 0.8507 | 0.3648 | 0.3636 | -0.0006 | -0.0014 | 0.0001 |
| 592 | 0.8289 | 0.8282 | 0.3204 | 0.3192 | -0.0007 | -0.0015 | 0.0001 |

Mean ROC-AUC: all 186 = 0.8456, top 75 = 0.8450; mean Brier Skill Score: 0.355 vs 0.354.

Top 15 by gain: decayed_trips_hl30, hist_hit_rate_8w, cv_weekly_trips_12w, shopdays_x_recency_90d, personal_return_prob, baskets_count_30d, share_gaps_within_h_180d, mean_gap_90d, hist_hit_rate_24w, category_days_30d_grocery_dry, expected_days_to_next_trip, cv_weekly_spend_26w, classification_3, cv_gap_60d, mean_gap_180d

"""
Reproducible experiments quoted in the README (results written to docs/reports/experiments/):

- pool_selection    : statistical filter over the full 254-feature pool (254 -> 186, train cutoffs).
- model_based_selection : Tree Gain ranking on train cutoffs, k chosen on validation, backtest check (tried 186 -> 75; not adopted).
- model_development : baselines, draft models (254 vs 186), Logistic / LightGBM tuning and the model
                      choice, all on the train / validation cutoffs.
- feature_screening : model-free statistics of the pool (near-constant, near-duplicates, mutual information).
- feature_selection : four-stage selection of the previous version (200 -> 45), kept for reference.
- window_design     : lookback length and cutoff spacing (run on the previous 45-feature set).
"""

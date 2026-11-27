"""
Reproducible experiments quoted in the README (results written to docs/reports/experiments/):

- feature_selection     : four-stage selection over the 200-feature pool, confirmed on the 7-fold backtest.
- feature_screening     : model-free statistics of the pool (near-constant, near-duplicates, mutual information).
- hyperparameter_search : 30-config random search for LightGBM on the selected features (validation) and a
                          7-fold backtest check of the chosen shallow configuration.
- window_design         : lookback length and cutoff spacing, on the selected features.
"""

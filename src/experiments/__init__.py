"""
Reproducible experiments quoted in the README (results written to docs/reports/experiments/):

- hyperparameter_search : 30-config random search for LightGBM (selected on validation) and a
                          7-fold backtest check of the chosen shallow configuration.
- feature_backtest      : 7-fold confirmation of the temporal research feature groups.
- horizon_sensitivity   : 7-day vs 14-day prediction window.
"""

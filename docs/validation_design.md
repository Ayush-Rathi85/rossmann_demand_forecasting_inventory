# Validation Design — Rossmann 42-Day Demand Forecasting

1. **Forecast Horizon:** 42 days (6 weeks) ahead across all 1,115 stores simultaneously.
2. **Rolling-Origin Folds:**
   - **Fold 1 (Summer 2014):** Train `<= 2014-06-19` -> Test `2014-06-20` to `2014-07-31`.
   - **Fold 2 (Spring 2015):** Train `<= 2015-05-08` -> Test `2015-05-09` to `2015-06-19`.
   - **Fold 3 (Holdout — Summer 2015):** Train `<= 2015-06-19` -> Test `2015-06-20` to `2015-07-31`.
3. **Leakage Prevention:**
   - `Customers` (unknown at forecast time) and all sales lags `< 42 days` are excluded from the feature matrix.
   - Store-level target encodings (`store_mean_log`, `store_dow_promo_mean_log`) are fit only inside each fold's training window.
   - Hyperparameter tuning runs on Folds 1 and 2; Fold 3 is evaluated once at the end.

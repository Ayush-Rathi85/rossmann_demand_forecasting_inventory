# Retail Demand Forecasting & Newsvendor Inventory Planning (Rossmann)

**Author:** Ayush Rathi | M.Sc. Data Science, MAHE | [GitHub](https://github.com/Ayush-Rathi85) | [LinkedIn](https://linkedin.com/in/ayush-rathi04)

Multi-store 6-week (42-day) daily demand forecasting and quantile-based inventory optimization across 1,115 Rossmann stores (1,017,209 raw store-days; 844,338 active open store-days).

## Repository Contents

- `src/forecast.py` — RMSPE/WMAPE evaluation, 42-day rolling-origin fold splitter, leakage-safe store feature builder (`lags >= 42` days, `Customers` excluded), LightGBM point/quantile trainer, and Newsvendor cost simulator.
- `app/streamlit_app.py` — Interactive Streamlit dashboard over a 50-store forecast sample (`data/dashboard_forecast_sample.parquet`) with promo-effect toggle and live Newsvendor underage/overage cost sliders ($C_u, C_o$).
- `notebooks/01_rossmann_lightgbm_shap_inventory.ipynb` — Executed modeling, error analysis, and Newsvendor simulation notebook.
- `docs/` — [Validation design](docs/validation_design.md) and [data quality note](docs/data_quality_note.md).
- `tests/test_forecast.py` — Unit tests for rolling-origin splits, feature lag safety, metrics, and Newsvendor simulation.

## Key Findings

- **Promo Uplift:** Paired within-store Wilcoxon signed-rank test shows a **+40.56%** median sales uplift on Promo days ($p = 2.99 \times 10^{-184}$). `log1p` transformation reduces sales skewness from 1.59 to -0.11.
- **42-Day Holdout (Summer 2015):** Global LightGBM (**RMSPE 0.1292, MAE €628.71, WMAPE 9.01%, Bias -€8.81**) outperforms Ridge (0.1581), Store Median DOW x Promo (0.1449), 52-week Seasonal Naive (0.1743), and Last-Week Same-Weekday (0.4101).
- **Quantile Intervals & Newsvendor Stocking ($C_u = €0.40, C_o = €0.10 \implies q^* = 0.80$):** 10th–90th quantile models achieve 72.14% raw out-of-sample coverage. In the 100-store offline Newsvendor evaluation (`outputs/05_newsvendor_policy_sim.csv`), stocking at the 80th percentile costs **€396,220** (98.52% fill rate) — 28.4% lower than stocking the point mean (€553,008). The interactive dashboard lets you vary $C_u$ and $C_o$ across the 50-store sample in `data/dashboard_forecast_sample.parquet`.

![Error Analysis and SHAP Drivers](assets/error_and_shap.png)

![Newsvendor Cost Curve and Prediction Intervals](assets/newsvendor_and_intervals.png)

## How to Run

```bash
pip install -r requirements.txt
make test
make app
```

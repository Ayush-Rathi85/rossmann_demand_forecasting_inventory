"""Unit tests for Rossmann demand forecasting, rolling-origin splits, feature pipeline, and Newsvendor simulation."""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from forecast import (  # noqa: E402
    build_store_features,
    evaluate_forecast,
    interpolate_quantile_forecast,
    optimal_newsvendor_quantile,
    rmspe,
    rolling_origin_splits,
    simulate_inventory_cost,
    train_quantile_forecaster,
    wmape,
)


def _make_synthetic_rossmann_panel(n_stores: int = 4, n_days: int = 220) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2015-01-01", periods=n_days, freq="D")
    rows = []
    for s in range(1, n_stores + 1):
        base = 4000.0 + 800.0 * s
        promo = ((np.arange(n_days) // 7) % 2 == 0).astype(int)
        dow = dates.dayofweek + 1
        sales = base * (1.0 + 0.35 * promo - 0.08 * (dow == 6)) + rng.normal(0.0, 180.0, size=n_days)
        for d, pr, sl in zip(dates, promo, sales):
            rows.append(
                {
                    "Store": s,
                    "Date": d,
                    "Sales": max(float(sl), 500.0),
                    "Customers": 600 + 50 * s,  # must be stripped by build_store_features
                    "Promo": int(pr),
                    "StoreType": "a" if s % 2 == 0 else "c",
                    "Assortment": "a" if s <= 2 else "c",
                    "CompetitionDistance": np.nan if s == 1 else 1200.0 * s,
                    "CompetitionOpenSinceYear": 2013,
                    "CompetitionOpenSinceMonth": 6,
                }
            )
    return pd.DataFrame(rows)


class TestRossmannForecast(unittest.TestCase):
    def test_rmspe_ignores_zero_actuals(self):
        y_t = np.array([0.0, 100.0, 200.0])
        y_p = np.array([50.0, 110.0, 180.0])
        self.assertAlmostEqual(rmspe(y_t, y_p), 0.10, places=5)

    def test_wmape_and_bias(self):
        res = evaluate_forecast([100, 200], [110, 190])
        self.assertAlmostEqual(res["wmape_pct"], 6.67, places=2)
        self.assertAlmostEqual(res["bias"], 0.0, places=2)
        self.assertAlmostEqual(wmape([100, 200], [110, 190]), 20.0 / 300.0, places=6)

    def test_rolling_origin_splits_zero_overlap_and_exact_42d_horizon(self):
        panel = _make_synthetic_rossmann_panel(n_stores=3, n_days=220)
        folds = rolling_origin_splits(panel, horizon_days=42, n_folds=3)
        self.assertEqual(len(folds), 3)

        prev_train_end = None
        for f in folds:
            train_dates = pd.to_datetime(panel.loc[f["train_idx"], "Date"])
            test_dates = pd.to_datetime(panel.loc[f["test_idx"], "Date"])

            # Zero index overlap and strict temporal ordering
            self.assertEqual(len(set(f["train_idx"]).intersection(set(f["test_idx"]))), 0)
            self.assertLess(train_dates.max(), test_dates.min())

            # Exact 42-day test horizon
            span_days = (test_dates.max().normalize() - test_dates.min().normalize()).days + 1
            self.assertEqual(span_days, 42)
            self.assertEqual(f["horizon_days"], 42)

            if prev_train_end is not None:
                self.assertGreater(train_dates.max(), prev_train_end)
            prev_train_end = train_dates.max()

    def test_build_store_features_no_short_lag_or_target_leakage(self):
        panel = _make_synthetic_rossmann_panel(n_stores=3, n_days=160)
        with self.assertRaises(ValueError):
            build_store_features(panel, horizon_days=14)

        folds = rolling_origin_splits(panel, horizon_days=42, n_folds=1)
        train_mask = panel.index.isin(folds[0]["train_idx"])
        fe1 = build_store_features(panel, horizon_days=42, train_mask=train_mask)

        # Confirm Customers is dropped and no lag < 42 exists
        self.assertNotIn("Customers", fe1.columns)
        lag_cols = [c for c in fe1.columns if "Sales_lag" in c]
        self.assertTrue(len(lag_cols) >= 3)
        for col in lag_cols:
            lag_num = int(col.replace("Sales_lag", ""))
            self.assertGreaterEqual(lag_num, 42)

        # Mutate test-window sales massively and verify train-fitted target encodings & test lags do NOT change
        panel_mutated = panel.copy()
        panel_mutated.loc[folds[0]["test_idx"], "Sales"] = 999_999.0
        fe2 = build_store_features(panel_mutated, horizon_days=42, train_mask=train_mask)

        test_dates = pd.to_datetime(panel.loc[folds[0]["test_idx"], "Date"]).unique()
        sub1 = fe1[fe1["Date"].isin(test_dates)].reset_index(drop=True)
        sub2 = fe2[fe2["Date"].isin(test_dates)].reset_index(drop=True)

        np.testing.assert_allclose(sub1["store_mean_log"], sub2["store_mean_log"])
        np.testing.assert_allclose(sub1["store_dow_promo_mean_log"], sub2["store_dow_promo_mean_log"])
        np.testing.assert_allclose(sub1["Sales_lag42"], sub2["Sales_lag42"])

    def test_train_quantile_forecaster_monotone_quantiles(self):
        panel = _make_synthetic_rossmann_panel(n_stores=4, n_days=180)
        fold = rolling_origin_splits(panel, horizon_days=42, n_folds=1)[0]
        res = train_quantile_forecaster(
            panel,
            fold["train_idx"],
            fold["test_idx"],
            lgb_params={"n_estimators": 40, "learning_rate": 0.1},
        )
        preds = res["predictions"]
        self.assertEqual(len(preds), len(fold["test_idx"]))
        self.assertTrue(np.all(preds["pred_q10"] <= preds["pred_q50"] + 1e-9))
        self.assertTrue(np.all(preds["pred_q50"] <= preds["pred_q80"] + 1e-9))
        self.assertTrue(np.all(preds["pred_q80"] <= preds["pred_q90"] + 1e-9))
        self.assertLess(res["metrics"]["rmspe"], 0.20)

        q75 = interpolate_quantile_forecast(preds, 0.75)
        self.assertTrue(np.all((q75 >= preds["pred_q50"] - 1e-6) & (q75 <= preds["pred_q80"] + 1e-6)))

    def test_newsvendor_critical_fractile_and_cost(self):
        self.assertAlmostEqual(optimal_newsvendor_quantile(0.40, 0.10), 0.80, places=6)
        with self.assertRaises(ValueError):
            optimal_newsvendor_quantile(0.0, 0.10)

        c_low = simulate_inventory_cost([100, 100], [80, 80], c_under=0.40, c_over=0.10)
        c_high = simulate_inventory_cost([100, 100], [120, 120], c_under=0.40, c_over=0.10)
        self.assertGreater(c_low["total_cost_eur"], c_high["total_cost_eur"])
        self.assertAlmostEqual(c_low["fill_rate_pct"], 80.0, places=2)
        self.assertAlmostEqual(c_high["fill_rate_pct"], 100.0, places=2)


if __name__ == "__main__":
    unittest.main()

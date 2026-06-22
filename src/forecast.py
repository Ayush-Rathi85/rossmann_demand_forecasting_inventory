"""Demand forecasting, rolling-origin validation, feature engineering, and Newsvendor inventory utilities for Rossmann."""

from __future__ import annotations

from typing import Iterable, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd


FORBIDDEN_RAW_COLUMNS = {"Customers"}


def rmspe(y_true: Sequence[float] | np.ndarray, y_pred: Sequence[float] | np.ndarray) -> float:
    """Root Mean Square Percentage Error computed over strictly positive actuals."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    mask = y_t > 0
    if not np.any(mask):
        return float("nan")
    return float(np.sqrt(np.mean(((y_t[mask] - y_p[mask]) / y_t[mask]) ** 2)))


def wmape(y_true: Sequence[float] | np.ndarray, y_pred: Sequence[float] | np.ndarray) -> float:
    """Weighted Mean Absolute Percentage Error (safe when individual zeros exist)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    denom = float(np.sum(np.abs(y_t)))
    return float(np.sum(np.abs(y_t - y_p)) / denom) if denom > 0 else float("nan")


def evaluate_forecast(y_true: Sequence[float] | np.ndarray, y_pred: Sequence[float] | np.ndarray) -> dict[str, float]:
    """Compute RMSPE, MAE, WMAPE (%), and Bias (Mean Error = pred - actual)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    return {
        "rmspe": round(rmspe(y_t, y_p), 5),
        "mae": round(float(np.mean(np.abs(y_t - y_p))), 2),
        "wmape_pct": round(wmape(y_t, y_p) * 100.0, 2),
        "bias": round(float(np.mean(y_p - y_t)), 2),
    }


def rolling_origin_splits(
    df: pd.DataFrame,
    horizon_days: int = 42,
    n_folds: int = 3,
    step_days: int | None = None,
    date_col: str = "Date",
) -> list[dict[str, object]]:
    """Construct expanding-window rolling-origin folds with an exact calendar-day horizon.

    Each fold splits ``df`` strictly by timestamp so that ``max(train_dates) < min(test_dates)``
    and each test window spans ``horizon_days`` calendar days inclusive.
    """
    if horizon_days < 1:
        raise ValueError("horizon_days must be >= 1.")
    if n_folds < 1:
        raise ValueError("n_folds must be >= 1.")

    step = horizon_days if step_days is None else step_days
    if step < 1:
        raise ValueError("step_days must be >= 1.")

    dates = pd.to_datetime(df[date_col])
    max_date = dates.max().normalize()
    min_date = dates.min().normalize()

    folds: list[dict[str, object]] = []
    for k in range(n_folds, 0, -1):
        offset_days = (k - 1) * step
        test_end = max_date - pd.Timedelta(days=offset_days)
        test_start = test_end - pd.Timedelta(days=horizon_days - 1)
        train_end = test_start - pd.Timedelta(days=1)

        if train_end < min_date:
            raise ValueError(
                f"Insufficient history ({min_date.date()} to {max_date.date()}) "
                f"for n_folds={n_folds} with horizon_days={horizon_days}."
            )

        day_norm = dates.dt.normalize()
        train_idx = df.index[day_norm <= train_end].to_numpy()
        test_idx = df.index[(day_norm >= test_start) & (day_norm <= test_end)].to_numpy()

        if len(train_idx) == 0 or len(test_idx) == 0:
            raise ValueError(f"Empty split encountered for window {test_start.date()}..{test_end.date()}.")

        folds.append(
            {
                "fold": len(folds) + 1,
                "train_idx": train_idx,
                "test_idx": test_idx,
                "train_end": train_end,
                "test_start": test_start,
                "test_end": test_end,
                "horizon_days": int((test_end - test_start).days + 1),
            }
        )
    return folds


def build_store_features(
    df: pd.DataFrame,
    horizon_days: int = 42,
    train_mask: pd.Series | np.ndarray | None = None,
) -> pd.DataFrame:
    """Build 6-week-ahead leakage-free store demand features.

    All sales lags and rolling statistics are shifted by at least ``horizon_days`` (>= 42 days)
    per store, ``Customers`` is dropped if present, and fold-level target encodings are estimated
    strictly from ``train_mask`` rows when supplied.
    """
    if horizon_days < 42:
        raise ValueError("Rossmann 6-week forecasting requires horizon_days >= 42 to prevent lag leakage.")

    out = df.copy()
    for col in FORBIDDEN_RAW_COLUMNS:
        if col in out.columns:
            out = out.drop(columns=[col])

    out["Date"] = pd.to_datetime(out["Date"])
    if train_mask is not None:
        out["_is_train"] = np.asarray(train_mask, dtype=bool)
    else:
        out["_is_train"] = True

    out = out.sort_values(["Store", "Date"]).reset_index(drop=True)

    # Calendar & cyclical encodings
    out["Year"] = out["Date"].dt.year
    out["Month"] = out["Date"].dt.month
    out["Day"] = out["Date"].dt.day
    out["DayOfWeek"] = out["Date"].dt.dayofweek + 1
    out["WeekOfYear"] = out["Date"].dt.isocalendar().week.astype(int)
    out["dow_sin"] = np.sin(2.0 * np.pi * (out["DayOfWeek"] - 1) / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * (out["DayOfWeek"] - 1) / 7.0)
    out["month_sin"] = np.sin(2.0 * np.pi * (out["Month"] - 1) / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * (out["Month"] - 1) / 12.0)

    if "Promo" not in out.columns:
        out["Promo"] = 0
    out["Promo"] = out["Promo"].fillna(0).astype(int)

    for opt_flag in ("SchoolHoliday", "Promo2"):
        if opt_flag not in out.columns:
            out[opt_flag] = 0
        out[opt_flag] = out[opt_flag].fillna(0).astype(int)

    if "StateHoliday" in out.columns:
        out["is_state_holiday"] = (~out["StateHoliday"].astype(str).isin(["0", "0.0", "nan", "None"])).astype(int)
    else:
        out["is_state_holiday"] = 0

    # Competition distance & tenure features
    if "CompetitionDistance" in out.columns:
        out["comp_dist_missing"] = out["CompetitionDistance"].isna().astype(int)
        out["CompetitionDistance"] = out["CompetitionDistance"].fillna(100_000.0).astype(float)
    else:
        out["comp_dist_missing"] = 1
        out["CompetitionDistance"] = 100_000.0

    if {"CompetitionOpenSinceYear", "CompetitionOpenSinceMonth"}.issubset(out.columns):
        comp_year = out["CompetitionOpenSinceYear"].fillna(out["Year"])
        comp_month = out["CompetitionOpenSinceMonth"].fillna(out["Month"])
        tenure = 12.0 * (out["Year"] - comp_year) + (out["Month"] - comp_month)
        has_comp = out["CompetitionOpenSinceYear"].notna() & out["CompetitionOpenSinceMonth"].notna()
        out["comp_tenure_months"] = np.where(has_comp, np.maximum(tenure, 0.0), 0.0)
    else:
        out["comp_tenure_months"] = 0.0

    # Categorical encodings for StoreType / Assortment
    for cat_col, mapping in (
        ("StoreType", {"a": 0, "b": 1, "c": 2, "d": 3}),
        ("Assortment", {"a": 0, "b": 1, "c": 2}),
    ):
        code_col = f"{cat_col.lower()}_code"
        if cat_col in out.columns:
            out[code_col] = out[cat_col].astype(str).map(mapping).fillna(-1).astype(int)
        else:
            out[code_col] = 0

    # Safe lags >= horizon_days (strictly >= 42 days)
    if "Sales" in out.columns:
        grouped_sales = out.groupby("Store", sort=False)["Sales"]
        for lag in (horizon_days, horizon_days + 7, horizon_days + 14, 364):
            out[f"Sales_lag{lag}"] = grouped_sales.shift(lag)

        shifted_base = grouped_sales.shift(horizon_days)
        out[f"Sales_roll14_mean_lag{horizon_days}"] = (
            shifted_base.groupby(out["Store"]).transform(lambda s: s.rolling(14, min_periods=3).mean())
        )
        out[f"Sales_roll28_mean_lag{horizon_days}"] = (
            shifted_base.groupby(out["Store"]).transform(lambda s: s.rolling(28, min_periods=5).mean())
        )
        out[f"Sales_roll28_std_lag{horizon_days}"] = (
            shifted_base.groupby(out["Store"]).transform(lambda s: s.rolling(28, min_periods=5).std())
        )

        # In-fold target encodings on log1p(Sales), fit strictly on _is_train & Sales > 0
        train_sub = out.loc[out["_is_train"] & (out["Sales"] > 0)].copy()
        if len(train_sub) > 0:
            train_sub["_log_sales"] = np.log1p(train_sub["Sales"].astype(float))
            global_mean = float(train_sub["_log_sales"].mean())

            store_stats = train_sub.groupby("Store")["_log_sales"].agg(["mean", "count"])
            # Empirical Bayes shrinkage (m=20)
            smooth_store = (store_stats["count"] * store_stats["mean"] + 20.0 * global_mean) / (
                store_stats["count"] + 20.0
            )
            out["store_mean_log"] = out["Store"].map(smooth_store).fillna(global_mean)

            sdp_stats = train_sub.groupby(["Store", "DayOfWeek", "Promo"])["_log_sales"].agg(["mean", "count"])
            sdp_df = sdp_stats.reset_index()
            sdp_df["prior"] = sdp_df["Store"].map(smooth_store).fillna(global_mean)
            sdp_df["store_dow_promo_mean_log"] = (
                sdp_df["count"] * sdp_df["mean"] + 10.0 * sdp_df["prior"]
            ) / (sdp_df["count"] + 10.0)
            out = out.merge(
                sdp_df[["Store", "DayOfWeek", "Promo", "store_dow_promo_mean_log"]],
                on=["Store", "DayOfWeek", "Promo"],
                how="left",
            )
            out["store_dow_promo_mean_log"] = out["store_dow_promo_mean_log"].fillna(out["store_mean_log"])
        else:
            out["store_mean_log"] = np.nan
            out["store_dow_promo_mean_log"] = np.nan

    out = out.drop(columns=["_is_train"])
    return out


DEFAULT_FEATURE_COLS = [
    "Store",
    "Promo",
    "Promo2",
    "SchoolHoliday",
    "is_state_holiday",
    "Year",
    "Month",
    "Day",
    "DayOfWeek",
    "WeekOfYear",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "CompetitionDistance",
    "comp_dist_missing",
    "comp_tenure_months",
    "storetype_code",
    "assortment_code",
    "Sales_lag42",
    "Sales_lag49",
    "Sales_lag56",
    "Sales_lag364",
    "Sales_roll14_mean_lag42",
    "Sales_roll28_mean_lag42",
    "Sales_roll28_std_lag42",
    "store_mean_log",
    "store_dow_promo_mean_log",
]


def train_quantile_forecaster(
    df: pd.DataFrame,
    train_idx: Sequence[int] | np.ndarray,
    test_idx: Sequence[int] | np.ndarray,
    horizon_days: int = 42,
    quantiles: Iterable[float] = (0.10, 0.50, 0.80, 0.90),
    lgb_params: dict | None = None,
    random_state: int = 42,
) -> dict[str, object]:
    """Fit global LightGBM point + quantile models on log1p(Sales) using leakage-safe fold features."""
    train_mask = df.index.isin(train_idx)
    feat_df = build_store_features(df, horizon_days=horizon_days, train_mask=train_mask)

    # Map back via Store + Date to preserve exact train/test split membership
    train_keys = df.loc[train_idx, ["Store", "Date"]].copy()
    train_keys["Date"] = pd.to_datetime(train_keys["Date"])
    test_keys = df.loc[test_idx, ["Store", "Date"]].copy()
    test_keys["Date"] = pd.to_datetime(test_keys["Date"])

    train_fe = feat_df.merge(train_keys, on=["Store", "Date"], how="inner")
    test_fe = feat_df.merge(test_keys, on=["Store", "Date"], how="inner")

    train_fe = train_fe[train_fe["Sales"] > 0].copy()
    feature_cols = [c for c in DEFAULT_FEATURE_COLS if c in feat_df.columns]

    X_train = train_fe[feature_cols]
    y_train_log = np.log1p(train_fe["Sales"].to_numpy(dtype=float))
    X_test = test_fe[feature_cols]

    base_params = {
        "n_estimators": 200,
        "learning_rate": 0.06,
        "num_leaves": 31,
        "subsample_for_bin": 50_000,
        "min_child_samples": 20,
        "random_state": random_state,
        "n_jobs": -1,
        "verbose": -1,
    }
    if lgb_params:
        base_params.update(lgb_params)

    point_model = lgb.LGBMRegressor(objective="regression", **base_params)
    point_model.fit(X_train, y_train_log)

    preds_df = test_fe[["Store", "Date", "Promo", "Sales"]].copy()
    preds_df["pred_lgb"] = np.maximum(np.expm1(point_model.predict(X_test)), 0.0)

    q_list = sorted(float(q) for q in quantiles)
    quantile_models: dict[float, lgb.LGBMRegressor] = {}
    raw_q_preds = []
    for q in q_list:
        qm = lgb.LGBMRegressor(objective="quantile", alpha=q, **base_params)
        qm.fit(X_train, y_train_log)
        quantile_models[q] = qm
        raw_q_preds.append(np.maximum(np.expm1(qm.predict(X_test)), 0.0))

    if raw_q_preds:
        # Enforce monotone non-crossing quantiles row-wise
        stacked = np.maximum.accumulate(np.vstack(raw_q_preds), axis=0)
        for idx_q, q in enumerate(q_list):
            col_name = f"pred_q{int(round(q * 100)):02d}"
            preds_df[col_name] = stacked[idx_q]

    metrics = evaluate_forecast(preds_df["Sales"].to_numpy(), preds_df["pred_lgb"].to_numpy())
    return {
        "point_model": point_model,
        "quantile_models": quantile_models,
        "feature_cols": feature_cols,
        "predictions": preds_df,
        "metrics": metrics,
    }


def optimal_newsvendor_quantile(c_under: float, c_over: float) -> float:
    """Critical fractile q* = C_u / (C_u + C_o)."""
    if c_under <= 0 or c_over <= 0:
        raise ValueError("Costs must be strictly positive.")
    return float(c_under / (c_under + c_over))


def interpolate_quantile_forecast(df_preds: pd.DataFrame, target_quantile: float) -> np.ndarray:
    """Interpolate store-day demand quantile from precomputed [q10, q50, q80, q90] columns."""
    q = float(np.clip(target_quantile, 0.01, 0.99))
    anchor_qs = np.array([0.10, 0.50, 0.80, 0.90], dtype=float)
    anchor_vals = np.vstack(
        [
            df_preds["pred_q10"].to_numpy(dtype=float),
            df_preds["pred_q50"].to_numpy(dtype=float),
            df_preds["pred_q80"].to_numpy(dtype=float),
            df_preds["pred_q90"].to_numpy(dtype=float),
        ]
    )  # shape: (4, N)

    # Estimate scale sigma from Q90 - Q10 (2 * 1.28155 * sigma = 2.5631 * sigma)
    sigma = np.maximum((anchor_vals[3] - anchor_vals[0]) / 2.5631, 1.0)
    if q < 0.10:
        # Normal-tail offset below Q10 using approximate inverse-normal score
        from scipy.stats import norm

        z_shift = float(norm.ppf(q) - norm.ppf(0.10))
        return np.maximum(anchor_vals[0] + z_shift * sigma, 0.0)
    if q > 0.90:
        from scipy.stats import norm

        z_shift = float(norm.ppf(q) - norm.ppf(0.90))
        return np.maximum(anchor_vals[3] + z_shift * sigma, 0.0)

    # Piecewise linear interpolation across [0.10, 0.50, 0.80, 0.90]
    idx_hi = int(np.searchsorted(anchor_qs, q, side="right"))
    idx_hi = min(max(idx_hi, 1), len(anchor_qs) - 1)
    idx_lo = idx_hi - 1
    q_lo, q_hi = anchor_qs[idx_lo], anchor_qs[idx_hi]
    w = 0.0 if q_hi == q_lo else (q - q_lo) / (q_hi - q_lo)
    return (1.0 - w) * anchor_vals[idx_lo] + w * anchor_vals[idx_hi]


def simulate_inventory_cost(
    actual_sales: Sequence[float] | np.ndarray,
    stock_level: Sequence[float] | np.ndarray,
    c_under: float = 0.40,
    c_over: float = 0.10,
) -> dict[str, float]:
    """Evaluate total underage + overage inventory cost and achieved fill rate."""
    actual = np.asarray(actual_sales, dtype=float)
    stock = np.asarray(stock_level, dtype=float)
    under = np.maximum(actual - stock, 0.0)
    over = np.maximum(stock - actual, 0.0)
    under_cost = float(np.sum(under) * c_under)
    over_cost = float(np.sum(over) * c_over)
    total_actual = float(np.sum(actual))
    fill_rate = (float(np.sum(np.minimum(actual, stock))) / total_actual * 100.0) if total_actual > 0 else 100.0
    return {
        "underage_cost_eur": round(under_cost, 2),
        "overage_cost_eur": round(over_cost, 2),
        "total_cost_eur": round(under_cost + over_cost, 2),
        "fill_rate_pct": round(fill_rate, 2),
    }

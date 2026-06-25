"""Rossmann Retail Demand Forecasting & Newsvendor Inventory Dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from forecast import (  # noqa: E402
    evaluate_forecast,
    interpolate_quantile_forecast,
    optimal_newsvendor_quantile,
    simulate_inventory_cost,
)

st.set_page_config(page_title="Rossmann Demand & Inventory Planner", layout="wide")


@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sample_df = pd.read_parquet(ROOT / "data" / "dashboard_forecast_sample.parquet")
    worst_df = pd.read_csv(ROOT / "outputs" / "03_worst_20_stores.csv")
    nv_ref = pd.read_csv(ROOT / "outputs" / "05_newsvendor_policy_sim.csv")
    return sample_df, worst_df, nv_ref


raw_df, raw_worst, raw_nv = load_data()
df = raw_df.copy()
worst = raw_worst.copy()
nv_ref = raw_nv.copy()
df["Date"] = pd.to_datetime(df["Date"])

st.title("Rossmann 42-Day Demand Forecast & Newsvendor Inventory Planner")
st.caption(
    f"Interactive 50-store holdout sample ({len(df):,} open store-days, "
    f"{df['Date'].min().date()} to {df['Date'].max().date()}) from the 1,115-store global LightGBM + quantile pipeline."
)

with st.sidebar:
    st.header("Store & Promo Controls")
    store_ids = sorted(df["Store"].unique().tolist())
    sid = st.selectbox("Select Store ID", store_ids, index=0)
    show_no_promo = st.toggle("Show conditional No-Promo baseline", value=True)
    highlight_promo_days = st.toggle("Highlight scheduled Promo days", value=True)
    overlay_opt_stock = st.toggle("Overlay optimal q* stock curve on store chart", value=True)

    st.divider()
    st.header("Newsvendor Cost Parameters")
    c_under = st.slider(
        "Unit Underage / Lost-Margin Cost Cu (€ per €1 sales)",
        min_value=0.05,
        max_value=1.00,
        value=0.40,
        step=0.05,
    )
    c_over = st.slider(
        "Unit Overage / Holding & Spoilage Cost Co (€ per €1 sales)",
        min_value=0.05,
        max_value=0.80,
        value=0.10,
        step=0.05,
    )
    q_star = optimal_newsvendor_quantile(c_under, c_over)
    st.metric("Optimal Critical Fractile (q*)", f"{q_star:.2%}", f"Cu / (Cu + Co)")

tab1, tab2, tab3 = st.tabs(
    [
        "Store Forecast & Promo What-If",
        "Dynamic Newsvendor Cost Simulator",
        "Error Leaderboard & Store Diagnostics",
    ]
)

with tab1:
    sdf = df[df["Store"] == sid].sort_values("Date").copy()
    sdf["opt_stock"] = interpolate_quantile_forecast(sdf, q_star)
    store_metrics = evaluate_forecast(sdf["Sales"].to_numpy(), sdf["pred_lgb"].to_numpy())
    store_nv = simulate_inventory_cost(sdf["Sales"].to_numpy(), sdf["opt_stock"].to_numpy(), c_under, c_over)

    promo_mask = sdf["Promo"] == 1
    if promo_mask.any():
        est_uplift_pct = float(
            ((sdf.loc[promo_mask, "pred_lgb"] - sdf.loc[promo_mask, "pred_no_promo_estimate"])
             / sdf.loc[promo_mask, "pred_no_promo_estimate"].clip(lower=1.0)).mean()
            * 100.0
        )
    else:
        est_uplift_pct = 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Store Metadata",
        f"Type {sdf['StoreType'].iloc[0].upper()} / Assort {sdf['Assortment'].iloc[0].upper()}",
        f"{len(sdf)} open days",
    )
    k2.metric("Store Holdout RMSPE", f"{store_metrics['rmspe']:.4f}", f"WMAPE {store_metrics['wmape_pct']:.2f}%")
    k3.metric("Estimated Promo Uplift", f"+{est_uplift_pct:.1f}%", f"{int(promo_mask.sum())} promo days")
    k4.metric(
        f"Store Cost @ q*={q_star:.0%}",
        f"€{store_nv['total_cost_eur']:,.0f}",
        f"Fill rate {store_nv['fill_rate_pct']:.2f}%",
    )

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sdf["Date"], y=sdf["pred_q90"], line=dict(width=0), showlegend=False))
    fig.add_trace(
        go.Scatter(
            x=sdf["Date"],
            y=sdf["pred_q10"],
            fill="tonexty",
            fillcolor="rgba(20,184,166,0.18)",
            line=dict(width=0),
            name="10th–90th Prediction Interval",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sdf["Date"],
            y=sdf["Sales"],
            mode="lines+markers",
            name="Actual Sales",
            line=dict(color="#0f172a", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sdf["Date"],
            y=sdf["pred_lgb"],
            mode="lines",
            name="Point Forecast (Scheduled Promo)",
            line=dict(color="#0f766e", dash="dash", width=2),
        )
    )
    if show_no_promo:
        fig.add_trace(
            go.Scatter(
                x=sdf["Date"],
                y=sdf["pred_no_promo_estimate"],
                mode="lines",
                name="Conditional Estimate (Promo = 0)*",
                line=dict(color="#d97706", dash="dot", width=2),
            )
        )
    if overlay_opt_stock:
        fig.add_trace(
            go.Scatter(
                x=sdf["Date"],
                y=sdf["opt_stock"],
                mode="lines",
                name=f"Optimal Stocking Level (q* = {q_star:.2f})",
                line=dict(color="#2563eb", width=1.8),
            )
        )
    if highlight_promo_days and promo_mask.any():
        promo_days = sdf.loc[promo_mask]
        fig.add_trace(
            go.Scatter(
                x=promo_days["Date"],
                y=promo_days["Sales"],
                mode="markers",
                marker=dict(size=10, color="#dc2626", symbol="diamond"),
                name="Active Promo Day",
            )
        )
    fig.update_layout(
        title=f"Store {sid} — 42-Day Holdout Forecast, Uncertainty Band & Promo Schedule",
        xaxis_title="Date",
        yaxis_title="Daily Sales (€)",
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "*The 'Promo = 0' series evaluates the fitted model with Promo toggled off while holding other covariates fixed; "
        "treat it as a conditional model estimate rather than a randomized causal treatment effect."
    )

with tab2:
    st.subheader(f"Live 50-Store Inventory Cost Comparison (Cu = €{c_under:.2f}, Co = €{c_over:.2f} → q* = {q_star:.2%})")
    opt_stock_all = interpolate_quantile_forecast(df, q_star)
    policies = [
        ("10th Percentile (Lean Q10)", df["pred_q10"].to_numpy()),
        ("50th Percentile (Median Q50)", df["pred_q50"].to_numpy()),
        ("Point Mean Forecast (LightGBM)", df["pred_lgb"].to_numpy()),
        (f"Dynamic Optimal Quantile (q* = {q_star:.2f})", opt_stock_all),
        ("80th Percentile (Q80)", df["pred_q80"].to_numpy()),
        ("90th Percentile (Conservative Q90)", df["pred_q90"].to_numpy()),
    ]
    rows = []
    for label, stock_vec in policies:
        sim = simulate_inventory_cost(df["Sales"].to_numpy(), stock_vec, c_under=c_under, c_over=c_over)
        rows.append({"Stocking Policy": label, **sim})
    live_nv_df = pd.DataFrame(rows)

    mean_cost = live_nv_df.loc[live_nv_df["Stocking Policy"] == "Point Mean Forecast (LightGBM)", "total_cost_eur"].iloc[0]
    opt_row = live_nv_df.loc[live_nv_df["Stocking Policy"].str.startswith("Dynamic Optimal")].iloc[0]
    savings_pct = (mean_cost - opt_row["total_cost_eur"]) / max(mean_cost, 1.0) * 100.0

    m1, m2, m3 = st.columns(3)
    m1.metric("Optimal Policy Total Cost (50 Stores)", f"€{opt_row['total_cost_eur']:,.2f}", f"{savings_pct:+.1f}% vs. Point Mean")
    m2.metric("Achieved Fill Rate @ q*", f"{opt_row['fill_rate_pct']:.2f}%")
    m3.metric("Underage vs. Overage Split", f"€{opt_row['underage_cost_eur']:,.0f} / €{opt_row['overage_cost_eur']:,.0f}")

    st.dataframe(live_nv_df, use_container_width=True, hide_index=True)

    # Quantile sweep curve
    q_grid = np.linspace(0.05, 0.95, 37)
    sweep_rows = []
    for q_val in q_grid:
        s_vec = interpolate_quantile_forecast(df, float(q_val))
        res_q = simulate_inventory_cost(df["Sales"].to_numpy(), s_vec, c_under=c_under, c_over=c_over)
        sweep_rows.append({"quantile": float(q_val), **res_q})
    sweep_df = pd.DataFrame(sweep_rows)

    fig_cost = go.Figure()
    fig_cost.add_trace(
        go.Scatter(x=sweep_df["quantile"], y=sweep_df["total_cost_eur"], name="Total Cost (€)", line=dict(color="#0f172a", width=3))
    )
    fig_cost.add_trace(
        go.Scatter(x=sweep_df["quantile"], y=sweep_df["underage_cost_eur"], name="Underage Cost (€)", line=dict(color="#dc2626", dash="dot"))
    )
    fig_cost.add_trace(
        go.Scatter(x=sweep_df["quantile"], y=sweep_df["overage_cost_eur"], name="Overage Cost (€)", line=dict(color="#2563eb", dash="dot"))
    )
    fig_cost.add_vline(x=q_star, line_dash="dash", line_color="#0f766e", annotation_text=f"q* = {q_star:.2f}")
    fig_cost.update_layout(
        title="Total Newsvendor Inventory Cost Across Stocking Quantiles (50-Store Sample)",
        xaxis_title="Target Stocking Quantile (q)",
        yaxis_title="42-Day Portfolio Cost (€)",
        hovermode="x unified",
    )
    st.plotly_chart(fig_cost, use_container_width=True)

    with st.expander("Reference Benchmark Table (100-Store Evaluation Cohort @ Cu=€0.40, Co=€0.10)"):
        st.dataframe(nv_ref, use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Sample Error Breakdown by Store Type & Full-Chain 20 Worst Stores")
    by_type = (
        df.groupby("StoreType", as_index=False)
        .apply(lambda g: pd.Series(evaluate_forecast(g["Sales"].to_numpy(), g["pred_lgb"].to_numpy())), include_groups=False)
    )
    c_left, c_right = st.columns([1, 2])
    with c_left:
        st.markdown("**50-Store Sample Metrics by StoreType**")
        st.dataframe(by_type, use_container_width=True, hide_index=True)
        fig_bar = px.bar(by_type, x="StoreType", y="rmspe", color="StoreType", title="Holdout RMSPE by StoreType (Sample)")
        st.plotly_chart(fig_bar, use_container_width=True)
    with c_right:
        st.markdown("**20 Highest-RMSPE Stores Across All 1,115 Stores (Fold 3 Holdout)**")
        st.dataframe(worst, use_container_width=True, hide_index=True)

"""Page C: Consumption Forecast — Baseline models & extensible ML architecture."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard_components.forecasting import (
    evaluate_baseline_holdout,
    project_forward_baseline,
)
from dashboard_components.ui_components import (
    AMBER,
    CYAN,
    ELECTRIC_BLUE,
    apply_plotly_theme,
    render_kpi_card,
    render_page_header,
)


def render(df: pd.DataFrame) -> None:
    """Render the Consumption Forecast page."""
    render_page_header(
        title="Consumption Forecasting",
        subtitle="Baseline forecasting evaluation on historical holdout windows and forward baseline projection.",
        badge_text="Baseline Active • Advanced ML Pending",
        badge_style="amber",
    )

    st.info(
        "**Model Transparency:** Currently running **baseline models** "
        "(`SeasonalProfileBaseline` and `RidgeTemporalBaseline`). "
        "The `BaseForecaster` interface in `dashboard_components/forecasting.py` is prepared for a future "
        "advanced ML model (e.g., LightGBM / XGBoost), which has **not** been trained yet."
    )

    c_ctrl1, c_ctrl2 = st.columns(2)
    with c_ctrl1:
        horizon_label = st.radio(
            "Forecast Horizon",
            options=["24 Hours (1 Day)", "7 Days (168 Hours)"],
            horizontal=True,
        )
    with c_ctrl2:
        model_label = st.selectbox(
            "Baseline Model",
            options=[
                "Seasonal Hourly-Weekday Baseline",
                "Ridge Regression Baseline (Temporal + Temperature)",
            ],
        )

    horizon_hours = 24 if horizon_label.startswith("24") else 168
    model_key = "seasonal" if model_label.startswith("Seasonal") else "ridge"

    eval_df, metrics = evaluate_baseline_holdout(df, horizon_hours=horizon_hours, model_choice=model_key)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Model Type", "Baseline", metrics["model_name"].split("(")[0].strip())
    with k2:
        render_kpi_card("Holdout MAE", f"{metrics['mae']:,.2f} kWh", f"Last {horizon_hours}h actuals")
    with k3:
        render_kpi_card("Holdout RMSE", f"{metrics['rmse']:,.2f} kWh", f"Train rows: {metrics['train_rows']:,}")
    with k4:
        render_kpi_card("Advanced ML Model", "Not Trained", "BaseForecaster ready")

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    # 1. Holdout validation chart
    fig_val = go.Figure()
    fig_val.add_trace(
        go.Scatter(
            x=eval_df["timestamp"],
            y=eval_df["meter_reading"],
            mode="lines+markers",
            name="Actual Consumption",
            line=dict(color=CYAN, width=2),
        )
    )
    fig_val.add_trace(
        go.Scatter(
            x=eval_df["timestamp"],
            y=eval_df["baseline_pred"],
            mode="lines+markers",
            name="Baseline Prediction",
            line=dict(color=AMBER, width=2, dash="dash"),
        )
    )
    apply_plotly_theme(
        fig_val,
        height=380,
        title=f"Holdout Validation — Last {horizon_hours} Hours (Actual vs. Baseline)",
    )
    fig_val.update_xaxes(title_text="Timestamp")
    fig_val.update_yaxes(title_text="Meter Reading (kWh)")
    st.plotly_chart(fig_val, use_container_width=True)

    # 2. Forward baseline projection
    future_df = project_forward_baseline(df, horizon_hours=horizon_hours)
    recent_context = df.tail(min(72, len(df)))

    fig_fwd = go.Figure()
    fig_fwd.add_trace(
        go.Scatter(
            x=recent_context["timestamp"],
            y=recent_context["meter_reading"],
            mode="lines",
            name="Recent Historical Actuals",
            line=dict(color=ELECTRIC_BLUE, width=2),
        )
    )
    fig_fwd.add_trace(
        go.Scatter(
            x=future_df["timestamp"],
            y=future_df["baseline_forecast"],
            mode="lines+markers",
            name="Forward Seasonal Baseline",
            line=dict(color=CYAN, width=2, dash="dot"),
        )
    )
    apply_plotly_theme(
        fig_fwd,
        height=360,
        title=f"Forward Baseline Projection (+{horizon_hours} Hours Beyond Dataset End)",
    )
    fig_fwd.update_xaxes(title_text="Timestamp")
    fig_fwd.update_yaxes(title_text="Projected Meter Reading (kWh)")
    st.plotly_chart(fig_fwd, use_container_width=True)

    with st.expander("View Holdout Comparison Table"):
        st.dataframe(eval_df, use_container_width=True)

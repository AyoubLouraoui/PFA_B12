"""Page B: Energy Monitoring — Interactive time-series, aggregation, and temperature analysis."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard_components.data_loader import compute_kpis
from dashboard_components.ui_components import (
    AMBER,
    CYAN,
    ELECTRIC_BLUE,
    apply_plotly_theme,
    render_kpi_card,
    render_page_header,
)


def render(df: pd.DataFrame) -> None:
    """Render the Energy Monitoring page."""
    render_page_header(
        title="Energy Monitoring & Weather Correlation",
        subtitle="Filter by date range, switch between hourly, daily, and monthly views, and inspect temperature impact.",
        badge_text="Monitoring",
        badge_style="blue",
    )

    min_date = df["timestamp"].min().date()
    max_date = df["timestamp"].max().date()

    f1, f2, f3 = st.columns([2, 2, 1.5])
    with f1:
        date_range = st.date_input(
            "Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )
    with f2:
        granularity = st.selectbox(
            "Temporal Granularity",
            options=["Hourly", "Daily", "Monthly"],
            index=0,
        )
    with f3:
        include_zeros = st.checkbox("Include zero readings", value=True)

    # Normalize date_input output (can be single date while user is picking)
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
    else:
        start_date = end_date = date_range[0] if isinstance(date_range, tuple) else date_range

    mask = (df["timestamp"].dt.date >= start_date) & (df["timestamp"].dt.date <= end_date)
    filtered = df.loc[mask].copy()
    if not include_zeros:
        filtered = filtered[filtered["meter_reading"] > 0]

    if filtered.empty:
        st.warning("No observations match the selected filters.")
        return

    kpis = compute_kpis(filtered)
    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Filtered Total", f"{kpis['total']:,.1f} kWh", f"{kpis['n_obs']:,} rows")
    with k2:
        render_kpi_card("Filtered Mean", f"{kpis['mean']:,.2f} kWh", f"Min: {kpis['min']:,.2f} kWh")
    with k3:
        render_kpi_card("Filtered Peak", f"{kpis['max']:,.2f} kWh", "Within selected window")

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    # Aggregate according to granularity
    if granularity == "Hourly":
        agg_df = filtered[["timestamp", "meter_reading", "air_temperature"]].copy()
        y_title = "Meter Reading (kWh)"
    elif granularity == "Daily":
        agg_df = (
            filtered.set_index("timestamp")[["meter_reading", "air_temperature"]]
            .resample("D")
            .agg({"meter_reading": "sum", "air_temperature": "mean"})
            .reset_index()
        )
        y_title = "Daily Total Consumption (kWh)"
    else:
        agg_df = (
            filtered.set_index("timestamp")[["meter_reading", "air_temperature"]]
            .resample("MS")
            .agg({"meter_reading": "sum", "air_temperature": "mean"})
            .reset_index()
        )
        y_title = "Monthly Total Consumption (kWh)"

    fig_ts = go.Figure()
    fig_ts.add_trace(
        go.Scatter(
            x=agg_df["timestamp"],
            y=agg_df["meter_reading"],
            mode="lines+markers" if granularity != "Hourly" else "lines",
            name="Consumption",
            line=dict(color=CYAN, width=2),
        )
    )
    apply_plotly_theme(fig_ts, height=380, title=f"{granularity} Energy Consumption")
    fig_ts.update_xaxes(title_text="Timestamp")
    fig_ts.update_yaxes(title_text=y_title)
    st.plotly_chart(fig_ts, use_container_width=True)

    # Temperature vs Consumption analysis
    col_scatter, col_profile = st.columns(2)

    with col_scatter:
        valid_temp = filtered.dropna(subset=["air_temperature", "meter_reading"]).copy()
        valid_temp["Day Type"] = valid_temp["is_weekend"].map({0: "Weekday", 1: "Weekend"})
        fig_scatter = px.scatter(
            valid_temp,
            x="air_temperature",
            y="meter_reading",
            color="Day Type",
            color_discrete_map={"Weekday": ELECTRIC_BLUE, "Weekend": AMBER},
            opacity=0.55,
        )
        apply_plotly_theme(fig_scatter, height=360, title="Air Temperature vs. Energy Consumption")
        fig_scatter.update_xaxes(title_text="Air Temperature (°C)")
        fig_scatter.update_yaxes(title_text="Meter Reading (kWh)")
        st.plotly_chart(fig_scatter, use_container_width=True)

    with col_profile:
        if not valid_temp.empty:
            corr = valid_temp["air_temperature"].corr(valid_temp["meter_reading"])
            hourly_wk = (
                valid_temp.groupby(["hour", "Day Type"], as_index=False)["meter_reading"].mean()
            )
            fig_wk = px.line(
                hourly_wk,
                x="hour",
                y="meter_reading",
                color="Day Type",
                color_discrete_map={"Weekday": CYAN, "Weekend": AMBER},
                markers=True,
            )
            apply_plotly_theme(fig_wk, height=360, title="Weekday vs. Weekend Hourly Profile")
            fig_wk.update_xaxes(title_text="Hour (0–23)", dtick=2)
            fig_wk.update_yaxes(title_text="Mean Meter Reading (kWh)")
            st.plotly_chart(fig_wk, use_container_width=True)
            st.caption(f"Pearson correlation (air_temperature vs. meter_reading) on filtered data: **{corr:.3f}**")

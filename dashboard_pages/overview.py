"""Page A: Overview — Dynamic KPIs and high-level consumption patterns."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard_components.data_loader import compute_kpis
from dashboard_components.ui_components import (
    CYAN,
    ELECTRIC_BLUE,
    SOFT_BLUE,
    apply_plotly_theme,
    render_kpi_card,
    render_page_header,
)


def render(df: pd.DataFrame) -> None:
    """Render the Overview page."""
    render_page_header(
        title="Executive Energy Overview",
        subtitle="Real-time summary of Building 0 (Meter 0) hourly consumption computed directly from the processed dataset.",
        badge_text="Overview",
        badge_style="cyan",
    )

    kpis = compute_kpis(df)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Total Energy Consumption",
            f"{kpis['total']:,.1f} kWh",
            f"Zero readings: {kpis['zero_count']:,} ({kpis['zero_pct']:.1f}%)",
        )
    with c2:
        render_kpi_card(
            "Average Consumption",
            f"{kpis['mean']:,.2f} kWh",
            "Hourly mean across full period",
        )
    with c3:
        max_ts_str = (
            kpis["max_timestamp"].strftime("%Y-%m-%d %H:%M")
            if kpis["max_timestamp"] is not None
            else "N/A"
        )
        render_kpi_card(
            "Maximum Consumption",
            f"{kpis['max']:,.2f} kWh",
            f"Peak at {max_ts_str}",
        )
    with c4:
        render_kpi_card(
            "Observations",
            f"{kpis['n_obs']:,}",
            f"{df['timestamp'].min().strftime('%Y-%m-%d')} → {df['timestamp'].max().strftime('%Y-%m-%d')}",
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # 1. Energy consumption over time
    fig_time = go.Figure()
    fig_time.add_trace(
        go.Scatter(
            x=df["timestamp"],
            y=df["meter_reading"],
            mode="lines",
            name="Meter Reading",
            line=dict(color=CYAN, width=1.6),
            fill="tozeroy",
            fillcolor="rgba(0, 229, 255, 0.08)",
        )
    )
    apply_plotly_theme(fig_time, height=370, title="Energy Consumption Over Time (Hourly)")
    fig_time.update_xaxes(title_text="Timestamp")
    fig_time.update_yaxes(title_text="Meter Reading (kWh)")
    st.plotly_chart(fig_time, use_container_width=True)

    # 2. Consumption by hour & Consumption by month side by side
    col_left, col_right = st.columns(2)

    with col_left:
        hourly = df.groupby("hour", as_index=False)["meter_reading"].mean()
        fig_hour = px.bar(
            hourly,
            x="hour",
            y="meter_reading",
            color="meter_reading",
            color_continuous_scale=["#1e3a8a", ELECTRIC_BLUE, CYAN],
        )
        fig_hour.update_coloraxes(showscale=False)
        apply_plotly_theme(fig_hour, height=340, title="Average Consumption by Hour of Day")
        fig_hour.update_xaxes(title_text="Hour (0–23)", dtick=2)
        fig_hour.update_yaxes(title_text="Average Meter Reading (kWh)")
        st.plotly_chart(fig_hour, use_container_width=True)

    with col_right:
        monthly = df.groupby("month", as_index=False)["meter_reading"].mean()
        month_names = {
            1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
            7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
        }
        monthly["month_label"] = monthly["month"].map(month_names)
        fig_month = px.bar(
            monthly,
            x="month_label",
            y="meter_reading",
            color="meter_reading",
            color_continuous_scale=["#1e3a8a", SOFT_BLUE, CYAN],
        )
        fig_month.update_coloraxes(showscale=False)
        apply_plotly_theme(fig_month, height=340, title="Average Consumption by Month")
        fig_month.update_xaxes(title_text="Month")
        fig_month.update_yaxes(title_text="Average Meter Reading (kWh)")
        st.plotly_chart(fig_month, use_container_width=True)

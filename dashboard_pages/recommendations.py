"""Page E: Energy Recommendations — Data-driven insights from actual dataset observations."""

import html
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard_components.ui_components import (
    AMBER,
    CYAN,
    ELECTRIC_BLUE,
    apply_plotly_theme,
    render_kpi_card,
    render_page_header,
)


def render(df: pd.DataFrame) -> None:
    """Render the Energy Recommendations page."""
    render_page_header(
        title="Energy Intelligence & Recommendations",
        subtitle="Actionable observations derived dynamically from Building 0 consumption, nighttime load, and peak hours.",
        badge_text="Data-Driven Insights",
        badge_style="cyan",
    )

    valid = df.dropna(subset=["meter_reading"]).copy()
    night_mask = valid["hour"].between(0, 5)
    day_mask = valid["hour"].between(8, 18)

    night_df = valid[night_mask]
    day_df = valid[day_mask]

    night_mean = float(night_df["meter_reading"].mean()) if not night_df.empty else 0.0
    day_mean = float(day_df["meter_reading"].mean()) if not day_df.empty else 0.0
    night_nonzero_mean = (
        float(night_df.loc[night_df["meter_reading"] > 0, "meter_reading"].mean())
        if (night_df["meter_reading"] > 0).any()
        else 0.0
    )

    zero_count = int((valid["meter_reading"] == 0).sum())
    zero_pct = (zero_count / len(valid)) * 100.0 if len(valid) else 0.0

    hourly_means = valid.groupby("hour")["meter_reading"].mean()
    peak_hour = int(hourly_means.idxmax()) if not hourly_means.empty else 0
    peak_hour_val = float(hourly_means.max()) if not hourly_means.empty else 0.0

    p95_threshold = float(valid["meter_reading"].quantile(0.95)) if not valid.empty else 0.0
    high_periods = valid[valid["meter_reading"] >= p95_threshold]
    top_high_months = (
        high_periods["month"].value_counts().head(3).index.tolist()
        if not high_periods.empty
        else []
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Nighttime Mean (00–05h)", f"{night_mean:,.2f} kWh", f"Non-zero mean: {night_nonzero_mean:,.2f} kWh")
    with k2:
        render_kpi_card("Daytime Mean (08–18h)", f"{day_mean:,.2f} kWh", "Core operating hours")
    with k3:
        render_kpi_card("Peak Demand Hour", f"{peak_hour:02d}:00", f"Mean: {peak_hour_val:,.2f} kWh")
    with k4:
        render_kpi_card("Zero-Reading Hours", f"{zero_count:,}", f"{zero_pct:.1f}% of dataset")

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    # Nighttime vs Daytime comparison chart
    period_means = pd.DataFrame(
        {
            "Period": ["Nighttime (00:00–05:59)", "Morning/Evening Transition", "Daytime (08:00–18:59)"],
            "Mean Reading (kWh)": [
                night_mean,
                float(valid[~night_mask & ~day_mask]["meter_reading"].mean()),
                day_mean,
            ],
        }
    )

    fig = go.Figure(
        go.Bar(
            x=period_means["Period"],
            y=period_means["Mean Reading (kWh)"],
            marker_color=[ELECTRIC_BLUE, AMBER, CYAN],
            text=[f"{v:,.2f} kWh" for v in period_means["Mean Reading (kWh)"]],
            textposition="outside",
        )
    )
    apply_plotly_theme(fig, height=330, title="Nighttime vs. Daytime Average Consumption")
    fig.update_yaxes(title_text="Average Meter Reading (kWh)")
    st.plotly_chart(fig, use_container_width=True)

    # Data-driven recommendation cards
    st.subheader("Data-Driven Recommendations")

    ratio_pct = (night_mean / day_mean * 100.0) if day_mean > 0 else 0.0
    recs = [
        (
            "1. Audit Nighttime Base Load (00:00–05:59)",
            f"Nighttime consumption averages {night_mean:,.2f} kWh ({ratio_pct:.1f}% of the daytime average of "
            f"{day_mean:,.2f} kWh; {night_nonzero_mean:,.2f} kWh when excluding zero-reading hours). "
            "Review HVAC schedules, standby lighting, and equipment setbacks during unoccupied overnight hours.",
        ),
        (
            f"2. Peak Demand Management Around {peak_hour:02d}:00",
            f"The highest average hourly demand occurs at {peak_hour:02d}:00 ({peak_hour_val:,.2f} kWh). "
            "Consider pre-cooling strategies or staggering heavy electrical loads prior to this peak window.",
        ),
        (
            "3. Investigate High-Consumption Periods (Top 5%)",
            f"Observations above the 95th percentile ({p95_threshold:,.2f} kWh) occur most frequently in months "
            f"{', '.join(str(m) for m in top_high_months) if top_high_months else 'N/A'}. "
            "Cross-check cooling degree days and occupancy schedules during these months.",
        ),
        (
            "4. Account for Zero-Reading Intervals in Modeling",
            f"The dataset contains {zero_count:,} zero-reading hours ({zero_pct:.1f}% of observations). "
            "These zeros are preserved in all KPIs and should be explicitly handled (e.g., regime segmentation) "
            "when training future advanced ML forecasting models.",
        ),
    ]

    for title, body in recs:
        st.markdown(
            f"""
            <div class="rec-card">
                <h4>{html.escape(title)}</h4>
                <p>{html.escape(body)}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

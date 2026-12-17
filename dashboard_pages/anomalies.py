"""Page D: Anomaly Detection — Isolation Forest on energy & contextual features."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard_components.anomaly import detect_anomalies
from dashboard_components.ui_components import (
    CYAN,
    ROSE,
    apply_plotly_theme,
    render_kpi_card,
    render_page_header,
)


def render(df: pd.DataFrame) -> None:
    """Render the Anomaly Detection page."""
    render_page_header(
        title="Anomaly Detection",
        subtitle="Unsupervised Isolation Forest detection over meter readings, temperature, and temporal context.",
        badge_text="Isolation Forest",
        badge_style="rose",
    )

    st.warning(
        "**Important Interpretation Note:** A detected statistical anomaly does **not** necessarily indicate "
        "equipment failure. Unusual readings can also result from scheduled building events, occupancy shifts, "
        "meter commissioning/resets, or extreme weather conditions."
    )

    contamination = st.slider(
        "Anomaly Sensitivity (Expected Contamination Rate)",
        min_value=0.005,
        max_value=0.08,
        value=0.02,
        step=0.005,
        format="%.3f",
    )

    annotated, summary = detect_anomalies(df, contamination=contamination)
    anomalies_df = annotated[annotated["is_anomaly"]].copy()

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card(
            "Flagged Observations",
            f"{summary['total_anomalies']:,}",
            f"Out of {len(annotated):,} total rows",
        )
    with k2:
        render_kpi_card(
            "Anomaly Rate",
            f"{summary['anomaly_rate']:.2f}%",
            f"Contamination={contamination:.3f}",
        )
    with k3:
        max_anom = f"{anomalies_df['meter_reading'].max():,.2f} kWh" if not anomalies_df.empty else "N/A"
        render_kpi_card("Highest Flagged Value", max_anom, "Peak among flagged points")

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    normal_df = annotated[~annotated["is_anomaly"]]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=normal_df["timestamp"],
            y=normal_df["meter_reading"],
            mode="lines",
            name="Normal Consumption",
            line=dict(color=CYAN, width=1.4),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=anomalies_df["timestamp"],
            y=anomalies_df["meter_reading"],
            mode="markers",
            name="Detected Anomaly",
            marker=dict(color=ROSE, size=7, symbol="circle-open", line=dict(width=2, color=ROSE)),
        )
    )
    apply_plotly_theme(fig, height=400, title="Detected Anomalies Over Time")
    fig.update_xaxes(title_text="Timestamp")
    fig.update_yaxes(title_text="Meter Reading (kWh)")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Flagged Anomaly Dates & Values")
    if anomalies_df.empty:
        st.info("No anomalies detected at the current sensitivity setting.")
    else:
        display_cols = [
            "timestamp",
            "meter_reading",
            "air_temperature",
            "hour",
            "is_weekend",
            "anomaly_score",
        ]
        display_cols = [c for c in display_cols if c in anomalies_df.columns]
        st.dataframe(
            anomalies_df[display_cols].sort_values("timestamp", ascending=False),
            use_container_width=True,
        )

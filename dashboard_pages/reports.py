"""Page F: Reports — Summaries, filtered CSV export, and downloadable report."""

import pandas as pd
import streamlit as st

from dashboard_components.data_loader import compute_kpis, get_building_metadata
from dashboard_components.ui_components import render_kpi_card, render_page_header


def _build_markdown_report(df: pd.DataFrame, meta: dict) -> str:
    """Generate a concise Markdown summary report from the filtered dataset."""
    kpis = compute_kpis(df)
    monthly = (
        df.groupby("month")["meter_reading"]
        .agg(["count", "sum", "mean", "max"])
        .reset_index()
    )

    lines = [
        "# SMART BUILDING — ENERGY INTELLIGENCE REPORT",
        "",
        "## Building Context",
        f"- **Building ID:** {meta.get('building_id', 'N/A')}",
        f"- **Meter Type:** {meta.get('meter', 'N/A')}",
        f"- **Site ID:** {meta.get('site_id', 'N/A')}",
        f"- **Primary Use:** {meta.get('primary_use', 'N/A')}",
        f"- **Square Feet:** {meta.get('square_feet', 'N/A')}",
        "",
        "## Filtered Period Summary",
        f"- **Start:** {df['timestamp'].min()}",
        f"- **End:** {df['timestamp'].max()}",
        f"- **Observations:** {kpis['n_obs']:,}",
        f"- **Total Consumption:** {kpis['total']:,.2f} kWh",
        f"- **Average Consumption:** {kpis['mean']:,.2f} kWh",
        f"- **Maximum Consumption:** {kpis['max']:,.2f} kWh",
        f"- **Zero Readings:** {kpis['zero_count']:,} ({kpis['zero_pct']:.1f}%)",
        "",
        "## Monthly Breakdown",
        "| Month | Observations | Total (kWh) | Mean (kWh) | Max (kWh) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for _, row in monthly.iterrows():
        lines.append(
            f"| {int(row['month'])} | {int(row['count'])} | {row['sum']:,.2f} | {row['mean']:,.2f} | {row['max']:,.2f} |"
        )
    return "\n".join(lines)


def render(df: pd.DataFrame) -> None:
    """Render the Reports page."""
    render_page_header(
        title="Reports & Data Export",
        subtitle="Inspect monthly and weekday/weekend summaries, export filtered CSV data, or download a summary report.",
        badge_text="Export Ready",
        badge_style="blue",
    )

    min_date = df["timestamp"].min().date()
    max_date = df["timestamp"].max().date()

    date_range = st.date_input(
        "Filter Report Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
    else:
        start_date = end_date = date_range[0] if isinstance(date_range, tuple) else date_range

    filtered = df[
        (df["timestamp"].dt.date >= start_date) & (df["timestamp"].dt.date <= end_date)
    ].copy()

    if filtered.empty:
        st.warning("No records found for the selected date range.")
        return

    kpis = compute_kpis(filtered)
    meta = get_building_metadata(filtered)

    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card("Rows in Export", f"{kpis['n_obs']:,}", f"{start_date} → {end_date}")
    with c2:
        render_kpi_card("Total Consumption", f"{kpis['total']:,.2f} kWh", f"Mean: {kpis['mean']:,.2f} kWh")
    with c3:
        render_kpi_card("Peak Reading", f"{kpis['max']:,.2f} kWh", f"Zeros: {kpis['zero_count']:,}")

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    col_m, col_w = st.columns(2)
    with col_m:
        st.subheader("Monthly Summary")
        monthly_summary = (
            filtered.groupby("month", as_index=False)["meter_reading"]
            .agg(observations="count", total_kwh="sum", mean_kwh="mean", max_kwh="max")
        )
        st.dataframe(monthly_summary, use_container_width=True)

    with col_w:
        st.subheader("Weekday vs. Weekend Summary")
        wk_summary = filtered.copy()
        wk_summary["day_type"] = wk_summary["is_weekend"].map({0: "Weekday", 1: "Weekend"})
        wk_table = (
            wk_summary.groupby("day_type", as_index=False)["meter_reading"]
            .agg(observations="count", total_kwh="sum", mean_kwh="mean", max_kwh="max")
        )
        st.dataframe(wk_table, use_container_width=True)

    st.subheader("Downloads")
    d1, d2 = st.columns(2)
    with d1:
        csv_bytes = filtered.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Filtered Data (CSV)",
            data=csv_bytes,
            file_name=f"building_0_filtered_{start_date}_{end_date}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with d2:
        report_md = _build_markdown_report(filtered, meta).encode("utf-8")
        st.download_button(
            label="Download Summary Report (Markdown)",
            data=report_md,
            file_name=f"energy_report_{start_date}_{end_date}.md",
            mime="text/markdown",
            use_container_width=True,
        )

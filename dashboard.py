"""Main Streamlit entrypoint for SMART BUILDING — ENERGY INTELLIGENCE."""

from pathlib import Path
import html
import streamlit as st

from dashboard_components.data_loader import get_building_metadata, load_processed_data
from dashboard_pages import (
    anomalies,
    forecast,
    monitoring,
    overview,
    recommendations,
    reports,
)

st.set_page_config(
    page_title="SMART BUILDING — ENERGY INTELLIGENCE",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _load_css(css_path: Path = Path("assets/style.css")) -> None:
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def main() -> None:
    """Initialize theme, load processed dataset, and route sidebar navigation."""
    _load_css()

    try:
        df = load_processed_data()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    meta = get_building_metadata(df)

    with st.sidebar:
        st.markdown(
            """
            <div class="brand-box">
                <p class="brand-title">⚡ SMART BUILDING</p>
                <p class="brand-subtitle">ENERGY INTELLIGENCE • PFA_B12</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Navigation",
            options=[
                "Overview",
                "Energy Monitoring",
                "Consumption Forecast",
                "Anomaly Detection",
                "Energy Recommendations",
                "Reports",
            ],
            label_visibility="collapsed",
        )

        st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="section-card" style="padding: 0.9rem 1rem;">
                <div class="section-title" style="font-size: 0.85rem; color: #22d3ee;">BUILDING CONTEXT</div>
                <div class="meta-row"><span>Building ID</span><span>{html.escape(str(meta.get('building_id', 'N/A')))}</span></div>
                <div class="meta-row"><span>Meter</span><span>{html.escape(str(meta.get('meter', 'N/A')))}</span></div>
                <div class="meta-row"><span>Site ID</span><span>{html.escape(str(meta.get('site_id', 'N/A')))}</span></div>
                <div class="meta-row"><span>Primary Use</span><span>{html.escape(str(meta.get('primary_use', 'N/A')))}</span></div>
                <div class="meta-row"><span>Area (sq ft)</span><span>{html.escape(str(meta.get('square_feet', 'N/A')))}</span></div>
                <div class="meta-row" style="border-bottom: none;"><span>Year Built</span><span>{html.escape(str(meta.get('year_built', 'N/A')))}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    routes = {
        "Overview": overview.render,
        "Energy Monitoring": monitoring.render,
        "Consumption Forecast": forecast.render,
        "Anomaly Detection": anomalies.render,
        "Energy Recommendations": recommendations.render,
        "Reports": reports.render,
    }
    routes[page](df)


if __name__ == "__main__":
    main()

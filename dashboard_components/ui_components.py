"""Reusable UI helpers and Plotly theming for the dark-navy SaaS aesthetic."""

import html
from typing import Optional
import plotly.graph_objects as go
import streamlit as st

CYAN = "#00e5ff"
ELECTRIC_BLUE = "#3b82f6"
SOFT_BLUE = "#60a5fa"
EMERALD = "#10b981"
AMBER = "#f59e0b"
ROSE = "#f43f5e"
SLATE = "#94a3b8"


def render_page_header(title: str, subtitle: str, badge_text: Optional[str] = None, badge_style: str = "cyan") -> None:
    """Render a styled page header banner."""
    badge_html = ""
    if badge_text:
        badge_html = f'<span class="badge badge-{html.escape(badge_style)}" style="margin-bottom: 0.5rem;">{html.escape(badge_text)}</span><br/>'

    st.markdown(
        f"""
        <div class="page-header">
            {badge_html}
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, delta: str = "") -> None:
    """Render an individual rounded KPI card."""
    delta_html = f'<div class="kpi-delta">{html.escape(delta)}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_plotly_theme(fig: go.Figure, height: int = 400, title: Optional[str] = None) -> go.Figure:
    """Apply consistent dark-navy, cyan, and electric-blue styling to a Plotly figure."""
    layout_kwargs = dict(
        template="plotly_dark",
        paper_bgcolor="rgba(15, 28, 52, 0.55)",
        plot_bgcolor="rgba(6, 13, 27, 0.45)",
        font=dict(family="Inter, sans-serif", color="#e2e8f0", size=12),
        height=height,
        margin=dict(l=48, r=24, t=48 if title else 28, b=44),
        hovermode="x unified",
        legend=dict(
            bgcolor="rgba(6, 13, 27, 0.65)",
            bordercolor="rgba(56, 189, 248, 0.2)",
            borderwidth=1,
            font=dict(size=11),
        ),
        xaxis=dict(
            gridcolor="rgba(148, 163, 184, 0.12)",
            zerolinecolor="rgba(148, 163, 184, 0.15)",
        ),
        yaxis=dict(
            gridcolor="rgba(148, 163, 184, 0.12)",
            zerolinecolor="rgba(148, 163, 184, 0.15)",
        ),
    )
    if title:
        layout_kwargs["title"] = dict(
            text=title,
            font=dict(family="Space Grotesk, sans-serif", size=15, color="#f1f5f9"),
            x=0.02,
        )
    fig.update_layout(**layout_kwargs)
    return fig

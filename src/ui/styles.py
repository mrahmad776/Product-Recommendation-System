"""Global archival editorial CSS and flat Plotly theme for FolioLedger."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

COLORS: dict[str, str] = {
    "canvas": "#F4F0E6",
    "panel": "#EBE5D8",
    "inset": "#E2DACB",
    "border": "#C8BFAE",
    "border_strong": "#B5AA96",
    "ink": "#1C1915",
    "ink_secondary": "#575046",
    "accent": "#9A3412",
    "forest": "#2B4C3B",
    "sepia": "#6B5B45",
    "slate": "#475569",
    "ochre": "#8C6239",
}

PLOTLY_COLOR_SEQUENCE: list[str] = [
    "#1C1915",
    "#9A3412",
    "#2B4C3B",
    "#6B5B45",
    "#475569",
    "#8C6239",
]

PLOTLY_CONFIG: dict[str, bool] = {
    "displayModeBar": False,
    "responsive": True,
}


def clean_html(markup: str) -> str:
    """Strip indentation and blank lines so Markdown never treats HTML as code."""
    return "".join(line.strip() for line in markup.splitlines() if line.strip())


def inject_global_styles() -> None:
    """Inject Google Fonts and locked archival CSS into the Streamlit app."""
    css = """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&family=Newsreader:ital,opsz,wght@0,6..72,500;0,6..72,600;1,6..72,400&display=swap');

    html, body, [data-testid="stAppViewContainer"], .stApp {
        background-color: #F4F0E6 !important;
        color: #1C1915 !important;
        font-family: 'IBM Plex Sans', sans-serif !important;
    }

    [data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    #MainMenu,
    footer {
        display: none !important;
        visibility: hidden !important;
    }

    .block-container {
        max-width: 1420px !important;
        padding-top: 1.0rem !important;
        padding-bottom: 2.0rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
    }

    *, *::before, *::after {
        box-shadow: none !important;
        text-shadow: none !important;
    }

    h1, h2, h3, h4 {
        font-family: 'Newsreader', Georgia, serif !important;
        color: #1C1915 !important;
        letter-spacing: -0.01em !important;
        font-weight: 600 !important;
    }

    /* Hide CSS hook markers with zero layout height */
    div:has(> [data-testid="stMarkdown"] .fl-marker) {
        display: none !important;
        height: 0 !important;
        margin: 0 !important;
        padding: 0 !important;
    }

    /* Native st.container(border=True) -> flat archival panel */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #EBE5D8 !important;
        border: 1px solid #C8BFAE !important;
        border-radius: 0px !important;
        padding: 0.85rem 1rem !important;
    }

    /* Masthead elements */
    .fl-brand-wrap {
        display: flex;
        align-items: center;
        gap: 0.65rem;
    }

    .fl-brand-title {
        font-family: 'Newsreader', Georgia, serif !important;
        font-size: 1.65rem;
        font-weight: 600;
        line-height: 1.05;
        color: #1C1915;
        letter-spacing: -0.015em;
    }

    .fl-brand-sub {
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 0.66rem;
        letter-spacing: 0.07em;
        color: #575046;
        text-transform: uppercase;
        margin-top: 0.14rem;
    }

    .fl-stamp {
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 0.70rem;
        letter-spacing: 0.05em;
        color: #1C1915;
        background-color: #EBE5D8;
        border: 1px solid #B5AA96;
        padding: 0.36rem 0.6rem;
        display: inline-block;
        white-space: nowrap;
        font-variant-numeric: tabular-nums;
    }

    .fl-masthead-rule {
        border: none;
        border-top: 1px solid #1C1915;
        margin: 0.55rem 0 1.05rem 0;
    }

    .fl-footer-rule {
        border: none;
        border-top: 1px solid #C8BFAE;
        margin: 1.8rem 0 0.75rem 0;
    }

    .fl-row-rule {
        border: none;
        border-top: 1px solid #C8BFAE;
        margin: 0.38rem 0;
    }

    /* Default Secondary Buttons */
    .stButton > button,
    .stDownloadButton > button {
        border-radius: 0px !important;
        border: 1px solid #B5AA96 !important;
        background-color: #EBE5D8 !important;
        color: #1C1915 !important;
        font-family: 'IBM Plex Sans', sans-serif !important;
        font-size: 0.82rem !important;
        font-weight: 500 !important;
        padding: 0.40rem 0.65rem !important;
        min-height: 2.2rem !important;
        transition: background-color 0.08s linear, border-color 0.08s linear !important;
        transform: none !important;
    }

    .stButton > button *,
    .stDownloadButton > button * {
        color: #1C1915 !important;
        font-family: 'IBM Plex Sans', sans-serif !important;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        background-color: #E2DACB !important;
        border-color: #1C1915 !important;
        transform: none !important;
    }

    /* Primary Buttons: dark ink fill with crisp paper text */
    .stButton > button[kind="primary"],
    .stButton > button[data-testid="baseButton-primary"],
    .stButton > button[data-testid="stBaseButton-primary"] {
        background-color: #1C1915 !important;
        border: 1px solid #1C1915 !important;
        color: #F4F0E6 !important;
    }

    .stButton > button[kind="primary"] *,
    .stButton > button[data-testid="baseButton-primary"] *,
    .stButton > button[data-testid="stBaseButton-primary"] * {
        color: #F4F0E6 !important;
    }

    .stButton > button[kind="primary"]:hover,
    .stButton > button[data-testid="baseButton-primary"]:hover,
    .stButton > button[data-testid="stBaseButton-primary"]:hover {
        background-color: #9A3412 !important;
        border-color: #9A3412 !important;
        color: #F4F0E6 !important;
    }

    /* Surgical sibling selectors for Masthead Nav Tabs */
    div:has(> [data-testid="stMarkdown"] .fl-nav-active-mark) + div button {
        background-color: transparent !important;
        border: none !important;
        border-bottom: 2px solid #9A3412 !important;
        padding: 0.42rem 0.20rem !important;
        white-space: nowrap !important;
    }

    div:has(> [data-testid="stMarkdown"] .fl-nav-active-mark) + div button * {
        color: #1C1915 !important;
        font-weight: 600 !important;
        font-size: 0.83rem !important;
        white-space: nowrap !important;
    }

    div:has(> [data-testid="stMarkdown"] .fl-nav-inactive-mark) + div button {
        background-color: transparent !important;
        border: none !important;
        border-bottom: 2px solid transparent !important;
        padding: 0.42rem 0.20rem !important;
        white-space: nowrap !important;
    }

    div:has(> [data-testid="stMarkdown"] .fl-nav-inactive-mark) + div button * {
        color: #575046 !important;
        font-weight: 500 !important;
        font-size: 0.83rem !important;
        white-space: nowrap !important;
    }

    div:has(> [data-testid="stMarkdown"] .fl-nav-inactive-mark) + div button:hover {
        background-color: #EBE5D8 !important;
        border-bottom: 2px solid #B5AA96 !important;
    }

    div:has(> [data-testid="stMarkdown"] .fl-nav-inactive-mark) + div button:hover * {
        color: #1C1915 !important;
    }

    /* Surgical sibling selectors for + Add, Remove, and Footer Links */
    div:has(> [data-testid="stMarkdown"] .fl-add-mark) + div button {
        background-color: #F4F0E6 !important;
        border: 1px solid #9A3412 !important;
        padding: 0.28rem 0.5rem !important;
        min-height: 2.0rem !important;
    }

    div:has(> [data-testid="stMarkdown"] .fl-add-mark) + div button * {
        color: #9A3412 !important;
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 0.76rem !important;
        font-weight: 600 !important;
    }

    div:has(> [data-testid="stMarkdown"] .fl-add-mark) + div button:hover {
        background-color: #9A3412 !important;
    }

    div:has(> [data-testid="stMarkdown"] .fl-add-mark) + div button:hover * {
        color: #F4F0E6 !important;
    }

    div:has(> [data-testid="stMarkdown"] .fl-remove-mark) + div button {
        background-color: #F4F0E6 !important;
        border: 1px solid #C8BFAE !important;
        padding: 0.20rem 0.40rem !important;
        min-height: 1.85rem !important;
    }

    div:has(> [data-testid="stMarkdown"] .fl-remove-mark) + div button * {
        color: #575046 !important;
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 0.70rem !important;
    }

    div:has(> [data-testid="stMarkdown"] .fl-remove-mark) + div button:hover {
        border-color: #9A3412 !important;
    }

    div:has(> [data-testid="stMarkdown"] .fl-remove-mark) + div button:hover * {
        color: #9A3412 !important;
    }

    div:has(> [data-testid="stMarkdown"] .fl-footer-mark) + div button {
        background-color: transparent !important;
        border: none !important;
        border-bottom: 1px solid #B5AA96 !important;
        padding: 0.12rem 0.20rem !important;
        min-height: 1.6rem !important;
    }

    div:has(> [data-testid="stMarkdown"] .fl-footer-mark) + div button * {
        color: #575046 !important;
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 0.72rem !important;
        white-space: nowrap !important;
    }

    div:has(> [data-testid="stMarkdown"] .fl-footer-mark) + div button:hover {
        background-color: transparent !important;
        border-bottom-color: #9A3412 !important;
    }

    div:has(> [data-testid="stMarkdown"] .fl-footer-mark) + div button:hover * {
        color: #9A3412 !important;
    }

    /* Inputs, Selectboxes, Sliders, Expanders, DataFrames, Dialogs */
    [data-baseweb="select"] > div,
    [data-baseweb="input"] > div,
    [data-baseweb="base-input"],
    input,
    textarea {
        border-radius: 0px !important;
        background-color: #F4F0E6 !important;
        border-color: #B5AA96 !important;
        color: #1C1915 !important;
    }

    [data-baseweb="popover"] > div,
    [data-baseweb="menu"] {
        border-radius: 0px !important;
        background-color: #EBE5D8 !important;
        border: 1px solid #B5AA96 !important;
    }

    [data-testid="stSlider"] [role="slider"] {
        border-radius: 0px !important;
        background-color: #9A3412 !important;
        border: 1px solid #1C1915 !important;
    }

    [data-testid="stExpander"] {
        border-radius: 0px !important;
        border: 1px solid #C8BFAE !important;
        background-color: #E2DACB !important;
    }

    [data-testid="stExpander"] summary {
        background-color: #E2DACB !important;
        color: #1C1915 !important;
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 0.79rem !important;
    }

    [data-testid="stDataFrame"],
    [data-testid="stTable"] {
        border-radius: 0px !important;
        border: 1px solid #C8BFAE !important;
    }

    [data-testid="stDialog"] > div > div {
        border-radius: 0px !important;
        background-color: #F4F0E6 !important;
        border: 1px solid #1C1915 !important;
    }

    /* Headings & Section Labels */
    .fl-section-head {
        font-family: 'Newsreader', Georgia, serif !important;
        font-size: 1.24rem;
        font-weight: 600;
        color: #1C1915;
        border-bottom: 1px solid #1C1915;
        padding-bottom: 0.32rem;
        margin-bottom: 0.75rem;
    }

    .fl-section-kicker {
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 0.69rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #575046;
        margin-bottom: 0.18rem;
    }

    .fl-chart-title {
        font-family: 'Newsreader', Georgia, serif !important;
        font-size: 1.06rem;
        font-weight: 600;
        color: #1C1915;
        margin-bottom: 0.10rem;
    }

    .fl-chart-sub {
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 0.69rem;
        color: #575046;
        margin-bottom: 0.45rem;
        letter-spacing: 0.04em;
    }

    /* Badges & Metric Chips */
    .fl-badge-peak {
        display: inline-block;
        background-color: #2B4C3B;
        color: #F4F0E6 !important;
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 0.70rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        padding: 0.38rem 0.60rem;
        text-transform: uppercase;
        border: 1px solid #2B4C3B;
        white-space: nowrap;
    }

    .fl-badge-offpeak {
        display: inline-block;
        background-color: #575046;
        color: #F4F0E6 !important;
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 0.70rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        padding: 0.38rem 0.60rem;
        text-transform: uppercase;
        border: 1px solid #575046;
        white-space: nowrap;
    }

    .fl-chip-lift {
        display: inline-block;
        background-color: #2B4C3B;
        color: #F4F0E6 !important;
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 0.71rem;
        font-weight: 600;
        padding: 0.15rem 0.44rem;
        margin-right: 0.32rem;
        font-variant-numeric: tabular-nums;
    }

    .fl-chip-metric {
        display: inline-block;
        background-color: #E2DACB;
        color: #1C1915 !important;
        border: 1px solid #C8BFAE;
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 0.71rem;
        padding: 0.14rem 0.44rem;
        margin-right: 0.32rem;
        font-variant-numeric: tabular-nums;
    }

    .fl-chip-fallback {
        display: inline-block;
        background-color: #F4F0E6;
        color: #9A3412 !important;
        border: 1px solid #9A3412;
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 0.71rem;
        font-weight: 600;
        padding: 0.14rem 0.44rem;
        margin-right: 0.32rem;
        font-variant-numeric: tabular-nums;
    }

    /* KPI Ticker Strip */
    .fl-kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        border: 1px solid #C8BFAE;
        background-color: #EBE5D8;
        margin-bottom: 1.0rem;
    }

    .fl-kpi-cell {
        padding: 0.80rem 0.95rem;
        border-right: 1px solid #C8BFAE;
    }

    .fl-kpi-cell:last-child {
        border-right: none;
    }

    .fl-kpi-label {
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 0.69rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #575046;
        margin-bottom: 0.25rem;
    }

    .fl-kpi-value {
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 1.50rem;
        font-weight: 600;
        color: #1C1915;
        line-height: 1.1;
        font-variant-numeric: tabular-nums;
    }

    .fl-kpi-sub {
        font-family: 'IBM Plex Sans', sans-serif !important;
        font-size: 0.75rem;
        color: #575046;
        margin-top: 0.22rem;
    }

    /* Archival Ledger Tables */
    .fl-ledger-table {
        width: 100%;
        border-collapse: collapse;
        background-color: #EBE5D8;
        border: 1px solid #C8BFAE;
        font-size: 0.83rem;
    }

    .fl-ledger-table th {
        background-color: #E2DACB;
        color: #1C1915;
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 0.70rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        text-align: left;
        padding: 0.52rem 0.62rem;
        border-bottom: 1px solid #B5AA96;
    }

    .fl-ledger-table td {
        padding: 0.48rem 0.62rem;
        border-bottom: 1px solid #C8BFAE;
        color: #1C1915;
        vertical-align: top;
    }

    .fl-ledger-table tr.fl-winner-row td {
        background-color: #E2DACB;
        font-weight: 600;
    }

    .fl-mono {
        font-family: 'IBM Plex Mono', monospace !important;
        font-variant-numeric: tabular-nums;
    }

    .fl-status-pass {
        font-family: 'IBM Plex Mono', monospace !important;
        color: #2B4C3B !important;
        font-weight: 600;
        letter-spacing: 0.04em;
    }

    .fl-status-warn {
        font-family: 'IBM Plex Mono', monospace !important;
        color: #9A3412 !important;
        font-weight: 600;
        letter-spacing: 0.04em;
    }

    /* Storefront Cart & Recommendation Typography */
    .fl-rec-rank {
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 1.02rem;
        font-weight: 600;
        color: #9A3412;
        font-variant-numeric: tabular-nums;
    }

    .fl-rec-name {
        font-family: 'Newsreader', Georgia, serif !important;
        font-size: 1.05rem;
        font-weight: 600;
        color: #1C1915;
    }

    .fl-rec-price {
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 0.86rem;
        color: #575046;
        font-variant-numeric: tabular-nums;
    }

    .fl-rec-insight {
        font-family: 'IBM Plex Sans', sans-serif !important;
        font-size: 0.82rem;
        color: #575046;
        margin: 0.18rem 0 0.36rem 0;
        line-height: 1.38;
    }

    .fl-cart-header {
        background-color: #E2DACB;
        border: 1px solid #C8BFAE;
        padding: 0.42rem 0.62rem;
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 0.69rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #1C1915;
        margin-bottom: 0.35rem;
    }

    .fl-cart-empty {
        border: 1px solid #C8BFAE;
        background-color: #EBE5D8;
        padding: 0.65rem 0.75rem;
        color: #575046;
        font-size: 0.83rem;
    }

    .fl-cart-footer {
        background-color: #E2DACB;
        border: 1px solid #B5AA96;
        border-top: 1px solid #1C1915;
        padding: 0.55rem 0.72rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-top: 0.45rem;
    }

    .fl-footer-text {
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 0.72rem;
        color: #575046;
    }

    .fl-skel-block {
        background-color: #E2DACB;
        border: 1px solid #C8BFAE;
        width: 100%;
        margin-bottom: 0.70rem;
    }
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def apply_archival_plotly_theme(
    fig: go.Figure,
    height: int = 340,
    margin: dict[str, int] | None = None,
    show_legend: bool = True,
) -> go.Figure:
    """Apply flat archival print styling to any Plotly figure."""
    fig.update_layout(
        paper_bgcolor=COLORS["panel"],
        plot_bgcolor=COLORS["panel"],
        font={
            "family": "IBM Plex Sans, sans-serif",
            "color": COLORS["ink"],
            "size": 12,
        },
        colorway=PLOTLY_COLOR_SEQUENCE,
        height=height,
        margin=margin or {"l": 44, "r": 20, "t": 24, "b": 42},
        showlegend=show_legend,
        legend={
            "bgcolor": COLORS["canvas"],
            "bordercolor": COLORS["border"],
            "borderwidth": 1,
            "font": {"family": "IBM Plex Mono, monospace", "size": 11, "color": COLORS["ink"]},
        },
        hoverlabel={
            "bgcolor": COLORS["canvas"],
            "bordercolor": COLORS["ink"],
            "font": {"family": "IBM Plex Mono, monospace", "size": 11, "color": COLORS["ink"]},
        },
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor=COLORS["border"],
        gridwidth=1,
        linecolor=COLORS["border_strong"],
        linewidth=1,
        tickfont={"family": "IBM Plex Mono, monospace", "size": 11, "color": COLORS["ink"]},
        title_font={"family": "IBM Plex Sans, sans-serif", "size": 12, "color": COLORS["ink"]},
        zeroline=False,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=COLORS["border"],
        gridwidth=1,
        linecolor=COLORS["border_strong"],
        linewidth=1,
        tickfont={"family": "IBM Plex Mono, monospace", "size": 11, "color": COLORS["ink"]},
        title_font={"family": "IBM Plex Sans, sans-serif", "size": 12, "color": COLORS["ink"]},
        zeroline=False,
    )
    return fig

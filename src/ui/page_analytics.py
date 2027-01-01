"""Screen 03: Shop Exploratory Data Analysis (4 Core Visual Plots)."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.ui.styles import (
    COLORS,
    PLOTLY_COLOR_SEQUENCE,
    PLOTLY_CONFIG,
    apply_archival_plotly_theme,
    clean_html,
)

MONTH_ABBR: list[str] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]


def _fig_monthly_seasonality(transactions_df: pd.DataFrame) -> go.Figure:
    """Figure 01: Monthly basket volume line chart with Peak Season vertical bands."""
    monthly = (
        transactions_df.groupby("month")["basket_id"]
        .nunique()
        .reindex(range(1, 13), fill_value=0)
    )
    fig = go.Figure()

    fig.add_vrect(
        x0=1.6,
        x1=3.4,
        fillcolor=COLORS["inset"],
        opacity=0.85,
        line_width=1,
        line_color=COLORS["border"],
        layer="below",
        annotation_text="PEAK SEASON",
        annotation_position="top left",
        annotation_font={"family": "IBM Plex Mono, monospace", "size": 9, "color": COLORS["forest"]},
    )
    fig.add_vrect(
        x0=6.6,
        x1=8.4,
        fillcolor=COLORS["inset"],
        opacity=0.85,
        line_width=1,
        line_color=COLORS["border"],
        layer="below",
        annotation_text="PEAK SEASON",
        annotation_position="top left",
        annotation_font={"family": "IBM Plex Mono, monospace", "size": 9, "color": COLORS["forest"]},
    )

    fig.add_trace(
        go.Scatter(
            x=MONTH_ABBR,
            y=monthly.values,
            mode="lines+markers",
            line={"color": COLORS["ink"], "width": 2.2},
            marker={"color": COLORS["accent"], "size": 7, "line": {"width": 1, "color": COLORS["ink"]}},
            hovertemplate="%{x}: <b>%{y:,}</b> baskets<extra></extra>",
        )
    )
    fig.update_yaxes(title_text="Baskets")
    return apply_archival_plotly_theme(
        fig,
        height=255,
        margin={"l": 44, "r": 14, "t": 18, "b": 34},
        show_legend=False,
    )


def _fig_top10_products(basket_matrix: pd.DataFrame) -> go.Figure:
    """Figure 02: Horizontal terracotta bar chart of Top 10 purchased products."""
    counts = basket_matrix.sum(axis=0).sort_values(ascending=False).head(10).sort_values(ascending=True)
    fig = go.Figure(
        go.Bar(
            x=counts.values,
            y=counts.index,
            orientation="h",
            marker_color=COLORS["accent"],
            marker_line={"width": 1, "color": COLORS["ink"]},
            text=[f"{int(v):,}" for v in counts.values],
            textposition="outside",
            textfont={"family": "IBM Plex Mono, monospace", "size": 10, "color": COLORS["ink"]},
            hovertemplate="%{y}: <b>%{x:,}</b> baskets<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Basket Count", range=[0, float(counts.max()) * 1.18 if len(counts) else 10])
    fig.update_yaxes(showgrid=False)
    return apply_archival_plotly_theme(
        fig,
        height=255,
        margin={"l": 150, "r": 36, "t": 14, "b": 36},
        show_legend=False,
    )


def _fig_basket_size_distribution(basket_matrix: pd.DataFrame) -> go.Figure:
    """Figure 03: Flat sepia histogram of basket sizes with dashed vertical mean line."""
    sizes = basket_matrix.sum(axis=1)
    mean_val = float(sizes.mean()) if len(sizes) else 0.0
    dist = sizes.value_counts().sort_index()

    fig = go.Figure(
        go.Bar(
            x=dist.index.astype(int),
            y=dist.values,
            marker_color=COLORS["sepia"],
            marker_line={"width": 1, "color": COLORS["ink"]},
            hovertemplate="%{x} items: <b>%{y:,}</b> baskets<extra></extra>",
        )
    )
    fig.add_vline(
        x=mean_val,
        line_width=2,
        line_dash="dash",
        line_color=COLORS["accent"],
        annotation_text=f"Mean: {mean_val:.2f} items",
        annotation_position="top right",
        annotation_font={"family": "IBM Plex Mono, monospace", "size": 10, "color": COLORS["accent"]},
    )
    fig.update_xaxes(title_text="Unique Items per Basket", dtick=1)
    fig.update_yaxes(title_text="Baskets")
    return apply_archival_plotly_theme(
        fig,
        height=255,
        margin={"l": 46, "r": 16, "t": 18, "b": 36},
        show_legend=False,
    )


def _fig_category_revenue_share(transactions_df: pd.DataFrame) -> tuple[go.Figure, pd.DataFrame]:
    """Figure 04: Horizontal 100% stacked bar + aligned 6-row category share table."""
    cat_rev = (
        transactions_df.groupby("category", as_index=False)["total_price"]
        .sum()
        .sort_values("total_price", ascending=False)
        .reset_index(drop=True)
    )
    total_rev = float(cat_rev["total_price"].sum())
    cat_rev["share_pct"] = (cat_rev["total_price"] / total_rev * 100.0) if total_rev > 0 else 0.0

    fig = go.Figure()
    for idx, row in cat_rev.iterrows():
        color = PLOTLY_COLOR_SEQUENCE[idx % len(PLOTLY_COLOR_SEQUENCE)]
        fig.add_trace(
            go.Bar(
                name=str(row["category"]),
                x=[float(row["share_pct"])],
                y=["Revenue Share"],
                orientation="h",
                marker_color=color,
                marker_line={"width": 1, "color": COLORS["canvas"]},
                hovertemplate=(
                    f"{row['category']}: <b>{row['share_pct']:.1f}%</b> "
                    f"(${row['total_price']:,.2f})<extra></extra>"
                ),
            )
        )

    fig.update_layout(barmode="stack")
    apply_archival_plotly_theme(
        fig,
        height=76,
        margin={"l": 6, "r": 6, "t": 8, "b": 20},
        show_legend=False,
    )
    fig.update_xaxes(range=[0, 100], ticksuffix="%", showgrid=False)
    fig.update_yaxes(visible=False, showgrid=False)
    return fig, cat_rev


def render_analytics_page(artifacts: dict[str, Any]) -> None:
    """Render Screen 03: Clean 2x2 Shop Exploratory Data Analysis plots."""
    transactions_df: pd.DataFrame = (
        artifacts["transactions"] if "transactions" in artifacts else artifacts["transactions_df"]
    )
    basket_matrix: pd.DataFrame = artifacts["basket_matrix"]

    row1_l, row1_r = st.columns(2, gap="medium")
    with row1_l:
        with st.container(border=True):
            st.markdown(
                clean_html("""
                <div class="fl-chart-title">Figure 01: Monthly Sales &amp; Back-to-School Seasonality</div>
                <div class="fl-chart-sub">SHADED BANDS MARK MAR-APR &amp; AUG-SEP PEAK SURGES</div>
                """),
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                _fig_monthly_seasonality(transactions_df),
                use_container_width=True,
                config=PLOTLY_CONFIG,
            )

    with row1_r:
        with st.container(border=True):
            st.markdown(
                clean_html("""
                <div class="fl-chart-title">Figure 02: Top 10 Purchased Products</div>
                <div class="fl-chart-sub">RANKED BY BASKET APPEARANCE FREQUENCY</div>
                """),
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                _fig_top10_products(basket_matrix),
                use_container_width=True,
                config=PLOTLY_CONFIG,
            )

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    row2_l, row2_r = st.columns(2, gap="medium")
    with row2_l:
        with st.container(border=True):
            st.markdown(
                clean_html("""
                <div class="fl-chart-title">Figure 03: Basket Size Distribution</div>
                <div class="fl-chart-sub">UNIQUE ITEMS PER CHECKOUT BASKET</div>
                """),
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                _fig_basket_size_distribution(basket_matrix),
                use_container_width=True,
                config=PLOTLY_CONFIG,
            )

    with row2_r:
        with st.container(border=True):
            st.markdown(
                clean_html("""
                <div class="fl-chart-title">Figure 04: Category Revenue Share</div>
                <div class="fl-chart-sub">6 DEPARTMENTS | PROPORTIONAL LEDGER</div>
                """),
                unsafe_allow_html=True,
            )
            rev_fig, cat_rev = _fig_category_revenue_share(transactions_df)
            st.plotly_chart(rev_fig, use_container_width=True, config=PLOTLY_CONFIG)

            rows_html = []
            for idx, row in cat_rev.iterrows():
                swatch = PLOTLY_COLOR_SEQUENCE[idx % len(PLOTLY_COLOR_SEQUENCE)]
                rows_html.append(
                    f"<tr>"
                    f"<td style='padding:4px 6px; border-bottom:1px solid #D8CFC0;'>"
                    f"<span style='display:inline-block; width:8px; height:8px; background:{swatch}; margin-right:6px;'></span>"
                    f"{html.escape(str(row['category']))}</td>"
                    f"<td style='padding:4px 6px; border-bottom:1px solid #D8CFC0; text-align:right; font-family:IBM Plex Mono,monospace;'>"
                    f"${row['total_price']:,.2f}</td>"
                    f"<td style='padding:4px 6px; border-bottom:1px solid #D8CFC0; text-align:right; font-family:IBM Plex Mono,monospace; font-weight:600;'>"
                    f"{row['share_pct']:.1f}%</td>"
                    f"</tr>"
                )
            table_html = clean_html(f"""
            <table style="width:100%; border-collapse:collapse; font-size:0.78rem; color:#1C1915; margin-top:4px;">
                <thead>
                    <tr style="border-bottom:1px solid #1C1915; font-family:'IBM Plex Mono', monospace; font-size:0.70rem; color:#575046;">
                        <th style="text-align:left; padding:4px 6px;">DEPARTMENT</th>
                        <th style="text-align:right; padding:4px 6px;">REVENUE</th>
                        <th style="text-align:right; padding:4px 6px;">SHARE</th>
                    </tr>
                </thead>
                <tbody>{"".join(rows_html)}</tbody>
            </table>
            """)
            st.markdown(table_html, unsafe_allow_html=True)

"""Screen 04: Shop EDA (4 Plots), UCI Online Retail Audit, Business Rules, Tests & Ethics."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import UCI_CITATION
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

SUB_TABS: list[tuple[str, str]] = [
    ("eda", "01 Shop EDA (4 Plots)"),
    ("uci", "02 UCI Online Retail Audit"),
    ("rules_cat", "03 Business Rules & Catalogue"),
    ("tests_ethics", "04 Unit Tests & Ethics"),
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
        height=88,
        margin={"l": 6, "r": 6, "t": 8, "b": 20},
        show_legend=False,
    )
    fig.update_xaxes(range=[0, 100], ticksuffix="%", showgrid=False)
    fig.update_yaxes(visible=False, showgrid=False)
    return fig, cat_rev


def _fig_uci_stepdown(uci_log_df: pd.DataFrame) -> go.Figure:
    """Build step-down bar chart for the 5-step UCI Online Retail cleaning log."""
    fig = go.Figure()
    if uci_log_df.empty:
        fig.add_annotation(
            text="UCI cleaning log is empty (dataset offline or skipped).",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"family": "IBM Plex Mono, monospace", "size": 11, "color": COLORS["ink_secondary"]},
        )
        return apply_archival_plotly_theme(fig, height=270, show_legend=False)

    bar_colors = [
        COLORS["ink"],
        COLORS["sepia"],
        COLORS["slate"],
        COLORS["ochre"],
        COLORS["forest"],
    ][: len(uci_log_df)]

    fig.add_trace(
        go.Bar(
            x=uci_log_df["step_name"],
            y=uci_log_df["rows_remaining"],
            marker_color=bar_colors,
            marker_line={"width": 1, "color": COLORS["ink"]},
            text=[f"{int(v):,}" for v in uci_log_df["rows_remaining"]],
            textposition="outside",
            textfont={"family": "IBM Plex Mono, monospace", "size": 10},
        )
    )
    fig.update_yaxes(title_text="Rows Remaining")
    return apply_archival_plotly_theme(
        fig,
        height=280,
        margin={"l": 56, "r": 16, "t": 22, "b": 42},
        show_legend=False,
    )


def _render_subtab_eda(artifacts: dict[str, Any]) -> None:
    """Render Sub-tab 01: 2x2 EDA Grid + Lower 50/50 Governance Summary Strip."""
    transactions_df: pd.DataFrame = artifacts["transactions"]
    basket_matrix: pd.DataFrame = artifacts["basket_matrix"]
    uci_log_df: pd.DataFrame = artifacts["uci_cleaning_log"]
    test_df: pd.DataFrame = artifacts["test_verification_table"]
    br_df: pd.DataFrame = artifacts["business_rules_table"]

    r1_left, r1_right = st.columns(2, gap="medium")
    with r1_left:
        with st.container(border=True):
            st.markdown(
                clean_html("""
                <div class="fl-chart-title">Figure 01: Monthly Sales &amp; Back-to-School Seasonality</div>
                <div class="fl-chart-sub">SHADED BANDS MARK MAR-APR &amp; AUG-SEP PEAK SURGES</div>
                """),
                unsafe_allow_html=True,
            )
            st.plotly_chart(_fig_monthly_seasonality(transactions_df), use_container_width=True, config=PLOTLY_CONFIG)

    with r1_right:
        with st.container(border=True):
            st.markdown(
                clean_html("""
                <div class="fl-chart-title">Figure 02: Top 10 Purchased Products</div>
                <div class="fl-chart-sub">RANKED BY BASKET APPEARANCE FREQUENCY</div>
                """),
                unsafe_allow_html=True,
            )
            st.plotly_chart(_fig_top10_products(basket_matrix), use_container_width=True, config=PLOTLY_CONFIG)

    st.markdown("<div style='height:0.60rem;'></div>", unsafe_allow_html=True)

    r2_left, r2_right = st.columns(2, gap="medium")
    with r2_left:
        with st.container(border=True):
            st.markdown(
                clean_html("""
                <div class="fl-chart-title">Figure 03: Basket Size Distribution</div>
                <div class="fl-chart-sub">UNIQUE ITEMS PER CHECKOUT BASKET</div>
                """),
                unsafe_allow_html=True,
            )
            st.plotly_chart(_fig_basket_size_distribution(basket_matrix), use_container_width=True, config=PLOTLY_CONFIG)

    with r2_right:
        with st.container(border=True):
            st.markdown(
                clean_html("""
                <div class="fl-chart-title">Figure 04: Category Revenue Share</div>
                <div class="fl-chart-sub">6 DEPARTMENTS | PROPORTIONAL LEDGER</div>
                """),
                unsafe_allow_html=True,
            )
            cat_fig, cat_rev = _fig_category_revenue_share(transactions_df)
            st.plotly_chart(cat_fig, use_container_width=True, config=PLOTLY_CONFIG)

            cat_rows: list[str] = []
            for idx, row in cat_rev.iterrows():
                swatch = PLOTLY_COLOR_SEQUENCE[idx % len(PLOTLY_COLOR_SEQUENCE)]
                cat_rows.append(
                    "<tr>"
                    f'<td><span style="display:inline-block;width:9px;height:9px;background:{swatch};margin-right:7px;"></span>'
                    f'{html.escape(str(row["category"]))}</td>'
                    f'<td class="fl-mono" style="text-align:right;">${float(row["total_price"]):,.2f}</td>'
                    f'<td class="fl-mono" style="text-align:right;font-weight:600;">{float(row["share_pct"]):.1f}%</td>'
                    "</tr>"
                )
            st.markdown(
                '<table class="fl-ledger-table"><thead><tr><th>Department</th>'
                '<th style="text-align:right;">Revenue</th><th style="text-align:right;">Share</th></tr></thead>'
                f'<tbody>{"".join(cat_rows)}</tbody></table>',
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:0.60rem;'></div>", unsafe_allow_html=True)

    gov_left, gov_right = st.columns(2, gap="medium")

    with gov_left:
        with st.container(border=True):
            st.markdown(
                clean_html("""
                <div class="fl-chart-title">UCI Online Retail Cleaning Audit</div>
                <div class="fl-chart-sub">5-STEP PUBLIC DATASET VALIDATION LOG</div>
                """),
                unsafe_allow_html=True,
            )
            if uci_log_df.empty:
                st.markdown(
                    '<div class="fl-mono" style="font-size:0.78rem; color:#575046; padding:0.5rem 0;">'
                    'UCI Online_Retail.xlsx was offline or unavailable during the last pipeline run. '
                    'Place Online_Retail.xlsx in data/raw/ and re-run src.pipeline to populate step counts.'
                    '</div>',
                    unsafe_allow_html=True,
                )
            else:
                uci_rows = [
                    "<tr>"
                    f'<td class="fl-mono">0{int(r.step_order)}</td>'
                    f"<td>{html.escape(str(r.step_name))}</td>"
                    f'<td class="fl-mono" style="text-align:right;">{int(r.rows_removed):,}</td>'
                    f'<td class="fl-mono" style="text-align:right;font-weight:600;">{int(r.rows_remaining):,}</td>'
                    "</tr>"
                    for r in uci_log_df.itertuples(index=False)
                ]
                st.markdown(
                    '<table class="fl-ledger-table"><thead><tr><th>Step</th><th>Filter</th>'
                    '<th style="text-align:right;">Removed</th><th style="text-align:right;">Remaining</th></tr></thead>'
                    f'<tbody>{"".join(uci_rows)}</tbody></table>',
                    unsafe_allow_html=True,
                )
            st.markdown(
                f'<div class="fl-mono" style="font-size:0.70rem; color:#575046; margin-top:0.55rem;">'
                f'Citation: {html.escape(UCI_CITATION)}</div>',
                unsafe_allow_html=True,
            )

    with gov_right:
        with st.container(border=True):
            st.markdown(
                clean_html("""
                <div class="fl-chart-title">Governance, Pytest Verification &amp; Ethics</div>
                <div class="fl-chart-sub">SYSTEM COMPLIANCE &amp; FAIRNESS LEDGER</div>
                """),
                unsafe_allow_html=True,
            )
            pass_count = (
                int((test_df["status"] == "PASS").sum())
                if not test_df.empty and "status" in test_df.columns
                else 0
            )
            total_tests = len(test_df)
            pytest_summary = (
                f"{pass_count}/{total_tests} PASS (pytest verified)"
                if total_tests > 0
                else "Run pytest -v to generate verification table"
            )
            br_count = len(br_df)
            st.markdown(
                clean_html(f"""
                <table class="fl-ledger-table">
                    <thead><tr><th>Ref</th><th>Control Area</th><th>Status &amp; Summary</th></tr></thead>
                    <tbody>
                        <tr>
                            <td class="fl-mono">01</td>
                            <td><strong>Automated Pytest Suite</strong></td>
                            <td><span class="fl-status-pass">{html.escape(pytest_summary)}</span></td>
                        </tr>
                        <tr>
                            <td class="fl-mono">02</td>
                            <td><strong>Business Rules Engine</strong></td>
                            <td>{br_count} active rules enforcing lift/conf gating, diversity cap, and off-peak suppression.</td>
                        </tr>
                        <tr>
                            <td class="fl-mono">03</td>
                            <td><strong>Privacy &amp; Customer Fairness</strong></td>
                            <td>Pseudonymous synthetic IDs (zero PII), plain-language evidence, and seasonal relevance guardrails.</td>
                        </tr>
                    </tbody>
                </table>
                """),
                unsafe_allow_html=True,
            )


def _render_subtab_uci(artifacts: dict[str, Any]) -> None:
    """Render Sub-tab 02: Full UCI Online Retail Audit."""
    uci_log_df: pd.DataFrame = artifacts["uci_cleaning_log"]
    uci_rules_df: pd.DataFrame = artifacts["uci_top_rules"]
    uci_status: dict[str, Any] = artifacts["uci_status"]

    with st.container(border=True):
        st.markdown(
            clean_html(f"""
            <div class="fl-section-kicker">PUBLIC BENCHMARK ATTRIBUTION | CC BY 4.0</div>
            <div class="fl-mono" style="font-size:0.80rem;">
                Status: <strong>{html.escape(str(uci_status.get("status", "unknown")).upper())}</strong> |
                Country Scope: <strong>{html.escape(str(uci_status.get("country", "France")))}</strong> |
                Mined Rules: <strong>{int(uci_status.get("rules_count", len(uci_rules_df)))}</strong>
            </div>
            <div style="font-size:0.80rem; color:#575046; margin-top:0.35rem;">
                {html.escape(UCI_CITATION)}
            </div>
            """),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.60rem;'></div>", unsafe_allow_html=True)

    c_chart, c_log = st.columns([0.52, 0.48], gap="medium")
    with c_chart:
        with st.container(border=True):
            st.markdown(
                clean_html("""
                <div class="fl-chart-title">UCI Cleaning Funnel (Step-Down Row Counts)</div>
                <div class="fl-chart-sub">RAW -> NO C -> VALID DESCRIPTION -> QTY &gt; 0 -> COUNTRY FRANCE</div>
                """),
                unsafe_allow_html=True,
            )
            st.plotly_chart(_fig_uci_stepdown(uci_log_df), use_container_width=True, config=PLOTLY_CONFIG)

    with c_log:
        st.markdown(
            clean_html("""
            <div class="fl-section-kicker">AUDIT LOG</div>
            <div class="fl-section-head">uci_cleaning_log.csv</div>
            """),
            unsafe_allow_html=True,
        )
        if uci_log_df.empty:
            st.markdown("No cleaning log rows available.")
        else:
            st.dataframe(uci_log_df, use_container_width=True, hide_index=True)

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    st.markdown(
        clean_html("""
        <div class="fl-section-kicker">EXTERNAL FP-GROWTH RULES</div>
        <div class="fl-section-head">Top UCI Online Retail Association Rules (France)</div>
        """),
        unsafe_allow_html=True,
    )
    if uci_rules_df.empty:
        with st.container(border=True):
            st.markdown("No UCI rules exported yet. Ensure `data/raw/Online_Retail.xlsx` is present and run `python -m src.pipeline`.")
    else:
        st.dataframe(uci_rules_df, use_container_width=True, hide_index=True)


def _render_subtab_rules_catalogue(artifacts: dict[str, Any]) -> None:
    """Render Sub-tab 03: Business Rules Table, Searchable 60-SKU Catalogue, Data Dictionary."""
    br_df: pd.DataFrame = artifacts["business_rules_table"]
    cat_df: pd.DataFrame = artifacts["catalogue"]
    dict_df: pd.DataFrame = artifacts["data_dictionary"]

    st.markdown(
        clean_html("""
        <div class="fl-section-kicker">MERCHANDISING ENGINE SPECIFICATION</div>
        <div class="fl-section-head">Business Rules Table (BR-01 to BR-06)</div>
        """),
        unsafe_allow_html=True,
    )
    st.dataframe(br_df, use_container_width=True, hide_index=True)

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)
    st.markdown(
        clean_html("""
        <div class="fl-section-kicker">BOOK &amp; STATIONERY INVENTORY</div>
        <div class="fl-section-head">Searchable 60-SKU Product Catalogue</div>
        """),
        unsafe_allow_html=True,
    )
    f_search, f_cat = st.columns([0.62, 0.38], gap="small")
    with f_search:
        sku_query = st.text_input(
            "Search SKU or product",
            placeholder="Search by SKU ID or product name...",
            key="an_cat_search",
            label_visibility="collapsed",
        )
    with f_cat:
        categories = ["All Categories"] + sorted(cat_df["category"].unique().tolist())
        selected_cat = st.selectbox(
            "Category filter",
            options=categories,
            key="an_cat_filter",
            label_visibility="collapsed",
        )

    cat_filtered = cat_df.copy()
    if selected_cat != "All Categories":
        cat_filtered = cat_filtered.loc[cat_filtered["category"] == selected_cat]
    if sku_query.strip():
        q = sku_query.strip().lower()
        cat_filtered = cat_filtered.loc[
            cat_filtered["product_id"].str.lower().str.contains(q, regex=False)
            | cat_filtered["product_name"].str.lower().str.contains(q, regex=False)
        ]

    st.dataframe(
        cat_filtered,
        use_container_width=True,
        hide_index=True,
        column_config={"price": st.column_config.NumberColumn("price ($)", format="$%.2f")},
    )

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)
    st.markdown(
        clean_html("""
        <div class="fl-section-kicker">SCHEMA DOCUMENTATION</div>
        <div class="fl-section-head">Data Dictionary</div>
        """),
        unsafe_allow_html=True,
    )
    st.dataframe(dict_df, use_container_width=True, hide_index=True)


def _render_subtab_tests_ethics(artifacts: dict[str, Any]) -> None:
    """Render Sub-tab 04: Automated Unit Test Verification Table & Ethics/Fairness Note."""
    test_df: pd.DataFrame = artifacts["test_verification_table"]

    st.markdown(
        clean_html("""
        <div class="fl-section-kicker">AUTOMATED VERIFICATION SUITE</div>
        <div class="fl-section-head">Pytest Verification Table (8 Unit Tests)</div>
        """),
        unsafe_allow_html=True,
    )
    if test_df.empty:
        with st.container(border=True):
            st.markdown("No test report found at `outputs/reports/test_verification_table.csv`. Run `pytest -v` to generate it.")
    else:
        rows_html: list[str] = []
        for r in test_df.itertuples(index=False):
            status_cls = "fl-status-pass" if str(r.status) == "PASS" else "fl-status-warn"
            rows_html.append(
                "<tr>"
                f'<td class="fl-mono">{html.escape(str(r.test_id))}</td>'
                f'<td class="fl-mono">{html.escape(str(r.test_name))}</td>'
                f"<td>{html.escape(str(r.input_summary))}</td>"
                f"<td>{html.escape(str(r.expected_result))}</td>"
                f"<td>{html.escape(str(r.actual_result))}</td>"
                f'<td class="{status_cls}">{html.escape(str(r.status))}</td>'
                "</tr>"
            )
        st.markdown(
            '<table class="fl-ledger-table"><thead><tr>'
            '<th>ID</th><th>Test Name</th><th>Input Summary</th><th>Expected</th><th>Actual</th><th>Status</th>'
            f'</tr></thead><tbody>{"".join(rows_html)}</tbody></table>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:1.0rem;'></div>", unsafe_allow_html=True)
    st.markdown(
        clean_html("""
        <div class="fl-section-kicker">RESPONSIBLE DATA MINING</div>
        <div class="fl-section-head">Ethics, Customer Fairness &amp; Limitations Note</div>
        """),
        unsafe_allow_html=True,
    )
    st.markdown(
        clean_html("""
        <table class="fl-ledger-table">
            <thead>
                <tr>
                    <th style="width:7%;">Ref</th>
                    <th style="width:24%;">Principle</th>
                    <th>Governance Implementation &amp; System Boundary</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td class="fl-mono">01</td>
                    <td><strong>Revenue vs. Customer Fairness</strong></td>
                    <td>Recommendations are ranked by statistical co-purchase relevance (confidence and lift) rather than unit margin alone. Every suggestion exposes its exact Lift, Confidence, and Support badge so shoppers understand why an add-on appears.</td>
                </tr>
                <tr>
                    <td class="fl-mono">02</td>
                    <td><strong>Avoiding Predatory Back-to-School Upselling</strong></td>
                    <td>Admission periods create budget pressure for families. Business Rule BR-04 suppresses Peak-Only Back-to-School bundles during Off-Peak months, while BR-05 limits any single department to 2 recommended items to avoid aggressive bundling of high-ticket items.</td>
                </tr>
                <tr>
                    <td class="fl-mono">03</td>
                    <td><strong>Anonymized Synthetic Identities</strong></td>
                    <td>All 300 customer IDs (CUST_0001 to CUST_0300) are deterministically synthesized pseudonyms with zero personally identifiable information (PII), payment attributes, or demographic profiling.</td>
                </tr>
                <tr>
                    <td class="fl-mono">04</td>
                    <td><strong>System Limitations</strong></td>
                    <td>Association rules assume stationary item-level co-occurrence within a season and cannot infer individual budget constraints, textbook edition updates, or live stock-out events without an inventory ERP feed. Cold-start SKUs with zero historical baskets rely on BR-06 popularity fallback until purchase history accumulates.</td>
                </tr>
            </tbody>
        </table>
        """),
        unsafe_allow_html=True,
    )


def render_analytics_page(artifacts: dict[str, Any]) -> None:
    """Render Screen 04: Analytics & UCI with 4 horizontal sub-navigation tabs."""
    if "an_subtab" not in st.session_state:
        st.session_state["an_subtab"] = "eda"

    sub_cols = st.columns(len(SUB_TABS), gap="small")
    for s_col, (sub_key, sub_label) in zip(sub_cols, SUB_TABS):
        is_sel = st.session_state["an_subtab"] == sub_key
        with s_col:
            if st.button(
                sub_label,
                key=f"an_sub_{sub_key}",
                type="primary" if is_sel else "secondary",
                use_container_width=True,
            ):
                st.session_state["an_subtab"] = sub_key
                st.rerun()

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    active_sub = str(st.session_state["an_subtab"])
    if active_sub == "eda":
        _render_subtab_eda(artifacts)
    elif active_sub == "uci":
        _render_subtab_uci(artifacts)
    elif active_sub == "rules_cat":
        _render_subtab_rules_catalogue(artifacts)
    else:
        _render_subtab_tests_ethics(artifacts)

"""Screen 02: Interactive Association Rule Explorer, Scatter Plot, and Network Graph."""

from __future__ import annotations

import html
from typing import Any

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.ui.styles import COLORS, PLOTLY_CONFIG, apply_archival_plotly_theme, clean_html

SCOPE_OPTIONS: list[str] = [
    "Global Rules",
    "Peak Season (BTS)",
    "Off-Peak Rules",
    "Peak-Only Diff",
]


def _compute_peak_only_diff(
    rules_peak: pd.DataFrame,
    rules_offpeak: pd.DataFrame,
) -> pd.DataFrame:
    """Return rules present in Peak Season that vanish during Off-Peak months."""
    if rules_peak.empty:
        return rules_peak.copy()
    if rules_offpeak.empty:
        diff = rules_peak.copy()
        diff["season_scope"] = "Peak-Only Diff"
        return diff

    offpeak_keys = set(
        zip(
            rules_offpeak["antecedents_str"].astype(str),
            rules_offpeak["consequents_str"].astype(str),
        )
    )
    mask = [
        (ant, cons) not in offpeak_keys
        for ant, cons in zip(
            rules_peak["antecedents_str"].astype(str),
            rules_peak["consequents_str"].astype(str),
        )
    ]
    diff = rules_peak.loc[mask].copy()
    diff["season_scope"] = "Peak-Only Diff"
    return diff.reset_index(drop=True)


def _build_scatter_figure(df: pd.DataFrame) -> go.Figure:
    """Build flat archival Support vs. Confidence Plotly scatter colored by Lift."""
    fig = go.Figure()
    if df.empty:
        fig.add_annotation(
            text="No rules match the current thresholds.",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"family": "IBM Plex Mono, monospace", "size": 12, "color": COLORS["ink_secondary"]},
        )
        return apply_archival_plotly_theme(fig, height=345, show_legend=False)

    hover_texts = [
        (
            f"<b>{row.antecedents_str} -> {row.consequents_str}</b><br>"
            f"Lift: {row.lift:.2f}x | Conf: {row.confidence:.2f} | Supp: {row.support:.3f}"
        )
        for row in df.itertuples(index=False)
    ]

    fig.add_trace(
        go.Scatter(
            x=df["support"],
            y=df["confidence"],
            mode="markers",
            text=hover_texts,
            hovertemplate="%{text}<extra></extra>",
            marker={
                "size": 9,
                "color": df["lift"],
                "colorscale": [
                    [0.0, COLORS["ink"]],
                    [0.5, COLORS["accent"]],
                    [1.0, COLORS["forest"]],
                ],
                "showscale": True,
                "colorbar": {
                    "title": {"text": "LIFT", "font": {"family": "IBM Plex Mono, monospace", "size": 10}},
                    "tickfont": {"family": "IBM Plex Mono, monospace", "size": 10},
                    "thickness": 11,
                    "outlinewidth": 1,
                    "outlinecolor": COLORS["border_strong"],
                },
                "line": {"width": 1, "color": COLORS["ink"]},
            },
        )
    )
    fig.update_xaxes(title_text="Support (Fraction of Baskets)")
    fig.update_yaxes(title_text="Confidence (Conditional Probability)")
    return apply_archival_plotly_theme(fig, height=345, show_legend=False)


def _build_network_figure(df: pd.DataFrame, max_rules: int = 25) -> go.Figure:
    """Build a NetworkX spring-layout bundle graph rendered with flat Plotly traces."""
    fig = go.Figure()
    if df.empty:
        fig.add_annotation(
            text="No rules available to construct product network.",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"family": "IBM Plex Mono, monospace", "size": 12, "color": COLORS["ink_secondary"]},
        )
        return apply_archival_plotly_theme(fig, height=345, show_legend=False)

    top_rules = df.sort_values(["lift", "confidence"], ascending=[False, False]).head(max_rules)
    graph = nx.DiGraph()

    for row in top_rules.itertuples(index=False):
        ants = [x.strip() for x in str(row.antecedents_str).split(",") if x.strip()]
        conss = [x.strip() for x in str(row.consequents_str).split(",") if x.strip()]
        for a in ants:
            for c in conss:
                if a == c:
                    continue
                prev = graph.get_edge_data(a, c)
                if prev is None or float(row.lift) > prev["lift"]:
                    graph.add_edge(a, c, lift=float(row.lift), confidence=float(row.confidence))

    if graph.number_of_nodes() == 0:
        return apply_archival_plotly_theme(fig, height=345, show_legend=False)

    pos = nx.spring_layout(graph, seed=42, k=1.15, iterations=60)

    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    for u, v in graph.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line={"width": 1.2, "color": COLORS["border_strong"]},
            hoverinfo="none",
        )
    )

    node_x: list[float] = []
    node_y: list[float] = []
    node_labels: list[str] = []
    node_hover: list[str] = []
    node_colors: list[str] = []
    node_sizes: list[int] = []

    components = list(nx.weakly_connected_components(graph))
    cluster_palette = [COLORS["accent"], COLORS["forest"], COLORS["ink"]]
    node_cluster_color: dict[str, str] = {}
    for comp_idx, comp in enumerate(components):
        color = cluster_palette[comp_idx % len(cluster_palette)]
        for node in comp:
            node_cluster_color[node] = color

    for node in graph.nodes():
        x_coord, y_coord = pos[node]
        deg = graph.degree(node)
        node_x.append(x_coord)
        node_y.append(y_coord)
        short_label = node if len(node) <= 22 else node[:20] + ".."
        node_labels.append(short_label)
        node_hover.append(f"<b>{node}</b><br>Connected Edges: {deg}")
        node_colors.append(node_cluster_color.get(node, COLORS["ink"]))
        node_sizes.append(min(10 + deg * 2, 22))

    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=node_labels,
            textposition="top center",
            textfont={"family": "IBM Plex Mono, monospace", "size": 9, "color": COLORS["ink"]},
            hovertext=node_hover,
            hovertemplate="%{hovertext}<extra></extra>",
            marker={
                "size": node_sizes,
                "color": node_colors,
                "line": {"width": 1, "color": COLORS["canvas"]},
            },
        )
    )

    apply_archival_plotly_theme(
        fig,
        height=345,
        margin={"l": 12, "r": 12, "t": 18, "b": 12},
        show_legend=False,
    )
    fig.update_xaxes(visible=False, showgrid=False)
    fig.update_yaxes(visible=False, showgrid=False)
    return fig


def render_rule_explorer_page(artifacts: dict[str, Any]) -> None:
    """Render Screen 02: Rule Explorer with sliders, scatter, network graph, and ledger."""
    if "re_scope" not in st.session_state:
        st.session_state["re_scope"] = "Peak Season (BTS)"

    rules_global: pd.DataFrame = artifacts["rules_global"]
    rules_peak: pd.DataFrame = artifacts["rules_peak"]
    rules_offpeak: pd.DataFrame = artifacts["rules_offpeak"]
    rules_peak_diff: pd.DataFrame = _compute_peak_only_diff(rules_peak, rules_offpeak)

    scope_map: dict[str, pd.DataFrame] = {
        "Global Rules": rules_global,
        "Peak Season (BTS)": rules_peak,
        "Off-Peak Rules": rules_offpeak,
        "Peak-Only Diff": rules_peak_diff,
    }

    with st.container(border=True):
        r1_scopes, r1_search, r1_export = st.columns([0.52, 0.34, 0.14], vertical_alignment="center")
        with r1_scopes:
            sc_cols = st.columns(len(SCOPE_OPTIONS), gap="small")
            for sc_col, sc_name in zip(sc_cols, SCOPE_OPTIONS):
                is_active = st.session_state["re_scope"] == sc_name
                with sc_col:
                    if st.button(
                        sc_name,
                        key=f"re_scope_{sc_name}",
                        type="primary" if is_active else "secondary",
                        use_container_width=True,
                    ):
                        st.session_state["re_scope"] = sc_name
                        st.rerun()

        with r1_search:
            search_query = st.text_input(
                "Filter rules",
                placeholder="Filter antecedent or consequent...",
                key="re_search_input",
                label_visibility="collapsed",
            )

        sl_sup, sl_conf, sl_lift = st.columns(3, gap="large")
        with sl_sup:
            min_support = st.slider(
                "Minimum Support",
                min_value=0.005,
                max_value=0.100,
                value=0.020,
                step=0.005,
                format="%.3f",
                key="re_min_support",
            )
        with sl_conf:
            min_confidence = st.slider(
                "Minimum Confidence",
                min_value=0.10,
                max_value=0.95,
                value=0.30,
                step=0.05,
                format="%.2f",
                key="re_min_confidence",
            )
        with sl_lift:
            min_lift = st.slider(
                "Minimum Lift",
                min_value=1.00,
                max_value=5.00,
                value=1.50,
                step=0.10,
                format="%.2f",
                key="re_min_lift",
            )

        active_scope = str(st.session_state["re_scope"])
        base_df = scope_map[active_scope].copy()

        if not base_df.empty:
            filtered = base_df.loc[
                (base_df["support"] >= min_support)
                & (base_df["confidence"] >= min_confidence)
                & (base_df["lift"] >= min_lift)
            ].copy()
            if search_query.strip():
                q = search_query.strip().lower()
                mask = (
                    filtered["antecedents_str"].astype(str).str.lower().str.contains(q, regex=False)
                    | filtered["consequents_str"].astype(str).str.lower().str.contains(q, regex=False)
                )
                filtered = filtered.loc[mask].copy()
        else:
            filtered = base_df

        with r1_export:
            csv_bytes = filtered.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Export CSV",
                data=csv_bytes,
                file_name=f"folioledger_rules_{active_scope.lower().replace(' ', '_')}.csv",
                mime="text/csv",
                key="re_export_csv_btn",
                use_container_width=True,
            )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # 4-Column Hairline KPI Ticker Strip
    n_filtered = len(filtered)
    mean_lift = float(filtered["lift"].mean()) if n_filtered else 0.0
    max_lift = float(filtered["lift"].max()) if n_filtered else 0.0
    peak_only_count = int(
        (
            (rules_peak_diff["support"] >= min_support)
            & (rules_peak_diff["confidence"] >= min_confidence)
            & (rules_peak_diff["lift"] >= min_lift)
        ).sum()
    ) if not rules_peak_diff.empty else 0

    st.markdown(
        clean_html(f"""
        <div class="fl-kpi-grid">
            <div class="fl-kpi-cell">
                <div class="fl-kpi-label">FILTERED RULES</div>
                <div class="fl-kpi-value">{n_filtered:,}</div>
                <div class="fl-kpi-sub">Active Scope: {html.escape(active_scope)}</div>
            </div>
            <div class="fl-kpi-cell">
                <div class="fl-kpi-label">MEAN LIFT</div>
                <div class="fl-kpi-value">{mean_lift:.2f}x</div>
                <div class="fl-kpi-sub">Average association strength</div>
            </div>
            <div class="fl-kpi-cell">
                <div class="fl-kpi-label">MAX LIFT</div>
                <div class="fl-kpi-value">{max_lift:.2f}x</div>
                <div class="fl-kpi-sub">Peak co-purchase multiplier</div>
            </div>
            <div class="fl-kpi-cell">
                <div class="fl-kpi-label">PEAK-ONLY RULES</div>
                <div class="fl-kpi-value">{peak_only_count:,}</div>
                <div class="fl-kpi-sub">Exclusive to Mar, Apr, Aug, Sep</div>
            </div>
        </div>
        """),
        unsafe_allow_html=True,
    )

    # Two-Column Plotly Analytical Row
    col_scatter, col_net = st.columns(2, gap="medium")

    with col_scatter:
        with st.container(border=True):
            st.markdown(
                clean_html("""
                <div class="fl-chart-title">Support vs. Confidence Landscape</div>
                <div class="fl-chart-sub">POINT COLOR ENCODES LIFT | HOVER FOR RULE METRICS</div>
                """),
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                _build_scatter_figure(filtered),
                use_container_width=True,
                config=PLOTLY_CONFIG,
            )

    with col_net:
        with st.container(border=True):
            st.markdown(
                clean_html("""
                <div class="fl-chart-title">Product Bundle Network Graph</div>
                <div class="fl-chart-sub">TOP 25 FILTERED RULES | SPRING-LAYOUT CO-PURCHASE CLUSTERS</div>
                """),
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                _build_network_figure(filtered, max_rules=25),
                use_container_width=True,
                config=PLOTLY_CONFIG,
            )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # Bottom Ledger Table
    st.markdown(
        clean_html("""
        <div class="fl-section-kicker">MINED ASSOCIATION LEDGER</div>
        <div class="fl-section-head">Mined Association Rules</div>
        """),
        unsafe_allow_html=True,
    )

    if filtered.empty:
        with st.container(border=True):
            st.markdown("No association rules pass the current Support, Confidence, Lift, and search filters.")
        return

    display_df = filtered[
        [
            "antecedents_str",
            "consequents_str",
            "season_scope",
            "support",
            "confidence",
            "lift",
            "leverage",
            "plain_insight",
        ]
    ].rename(
        columns={
            "antecedents_str": "Antecedent",
            "consequents_str": "Consequent",
            "season_scope": "Season",
            "support": "Support",
            "confidence": "Confidence",
            "lift": "Lift",
            "leverage": "Leverage",
            "plain_insight": "Plain-Language Insight",
        }
    )

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Support": st.column_config.NumberColumn(format="%.4f"),
            "Confidence": st.column_config.NumberColumn(format="%.4f"),
            "Lift": st.column_config.NumberColumn(format="%.2f"),
            "Leverage": st.column_config.NumberColumn(format="%.4f"),
        },
    )

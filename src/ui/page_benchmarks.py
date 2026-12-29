"""Screen 03: Apriori vs. FP-Growth Benchmarks, Bundle Recovery, and Offline Evaluation."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.ui.styles import COLORS, PLOTLY_CONFIG, apply_archival_plotly_theme, clean_html

BENCH_METRIC_OPTIONS: list[str] = [
    "Runtime (ms)",
    "Itemsets Count",
    "Rules Count",
]

K_OPTIONS: list[str] = ["k = 1", "k = 3", "k = 5", "All k"]


def _build_apriori_fpgrowth_chart(
    sensitivity_df: pd.DataFrame,
    metric_mode: str,
) -> go.Figure:
    """Build grouped bar chart comparing Apriori vs. FP-Growth across support grid."""
    fig = go.Figure()
    if sensitivity_df.empty:
        return apply_archival_plotly_theme(fig, height=310)

    x_labels = [f"supp {s:.2f}" for s in sensitivity_df["min_support"]]

    if metric_mode == "Runtime (ms)":
        fig.add_trace(
            go.Bar(
                name="Apriori (ms)",
                x=x_labels,
                y=sensitivity_df["apriori_ms"],
                marker_color=COLORS["accent"],
                marker_line={"width": 1, "color": COLORS["ink"]},
                text=[f"{v:.1f}" for v in sensitivity_df["apriori_ms"]],
                textposition="outside",
                textfont={"family": "IBM Plex Mono, monospace", "size": 10},
            )
        )
        fig.add_trace(
            go.Bar(
                name="FP-Growth (ms)",
                x=x_labels,
                y=sensitivity_df["fpgrowth_ms"],
                marker_color=COLORS["forest"],
                marker_line={"width": 1, "color": COLORS["ink"]},
                text=[f"{v:.1f}" for v in sensitivity_df["fpgrowth_ms"]],
                textposition="outside",
                textfont={"family": "IBM Plex Mono, monospace", "size": 10},
            )
        )
        fig.update_yaxes(title_text="Runtime (ms)")
    elif metric_mode == "Itemsets Count":
        fig.add_trace(
            go.Bar(
                name="Apriori Itemsets",
                x=x_labels,
                y=sensitivity_df["apriori_itemsets"],
                marker_color=COLORS["accent"],
                marker_line={"width": 1, "color": COLORS["ink"]},
                text=sensitivity_df["apriori_itemsets"],
                textposition="outside",
                textfont={"family": "IBM Plex Mono, monospace", "size": 10},
            )
        )
        fig.add_trace(
            go.Bar(
                name="FP-Growth Itemsets",
                x=x_labels,
                y=sensitivity_df["fpgrowth_itemsets"],
                marker_color=COLORS["forest"],
                marker_line={"width": 1, "color": COLORS["ink"]},
                text=sensitivity_df["fpgrowth_itemsets"],
                textposition="outside",
                textfont={"family": "IBM Plex Mono, monospace", "size": 10},
            )
        )
        fig.update_yaxes(title_text="Frequent Itemset Count")
    else:
        fig.add_trace(
            go.Bar(
                name="Mined Rules (lift > 1.0)",
                x=x_labels,
                y=sensitivity_df["rule_count"],
                marker_color=COLORS["ink"],
                marker_line={"width": 1, "color": COLORS["ink"]},
                text=sensitivity_df["rule_count"],
                textposition="outside",
                textfont={"family": "IBM Plex Mono, monospace", "size": 10},
            )
        )
        fig.update_yaxes(title_text="Association Rule Count")

    all_match = bool(sensitivity_df["itemsets_match"].all())
    note_text = (
        "Identical itemset counts at every threshold"
        if all_match
        else "Itemset parity check: mismatch detected"
    )
    fig.add_annotation(
        text=note_text,
        xref="paper",
        yref="paper",
        x=0.01,
        y=1.08,
        showarrow=False,
        font={"family": "IBM Plex Mono, monospace", "size": 10, "color": COLORS["forest"]},
    )

    fig.update_layout(barmode="group")
    return apply_archival_plotly_theme(
        fig,
        height=315,
        margin={"l": 46, "r": 16, "t": 38, "b": 38},
    )


def _build_eval_bar_chart(eval_df: pd.DataFrame, k_choice: str) -> go.Figure:
    """Build flat Plotly grouped bar chart for Hit Rate@k and Coverage@k."""
    fig = go.Figure()
    if eval_df.empty:
        return apply_archival_plotly_theme(fig, height=300)

    k_val = 5 if k_choice in ("k = 5", "All k") else (3 if k_choice == "k = 3" else 1)
    hr_col = f"hit_rate_at_{k_val}"
    cov_col = f"coverage_at_{k_val}"

    ordered_names = [
        "Popularity",
        "Global Rules",
        "Season-Aware Rules",
        "Cosine Similarity",
    ]
    plot_df = (
        eval_df.set_index("model")
        .reindex([m for m in ordered_names if m in set(eval_df["model"])])
        .reset_index()
    )

    fig.add_trace(
        go.Bar(
            name=f"Hit Rate@{k_val}",
            x=plot_df["model"],
            y=plot_df[hr_col],
            marker_color=COLORS["ink"],
            marker_line={"width": 1, "color": COLORS["ink"]},
            text=[f"{v:.3f}" for v in plot_df[hr_col]],
            textposition="outside",
            textfont={"family": "IBM Plex Mono, monospace", "size": 10},
        )
    )
    fig.add_trace(
        go.Bar(
            name=f"Coverage@{k_val}",
            x=plot_df["model"],
            y=plot_df[cov_col],
            marker_color=COLORS["ochre"],
            marker_line={"width": 1, "color": COLORS["ink"]},
            text=[f"{v:.3f}" for v in plot_df[cov_col]],
            textposition="outside",
            textfont={"family": "IBM Plex Mono, monospace", "size": 10},
        )
    )
    fig.update_layout(barmode="group")
    max_y = max(float(plot_df[hr_col].max()), float(plot_df[cov_col].max()))
    fig.update_yaxes(title_text="Score (0.0 to 1.0)", range=[0, min(1.08, max_y * 1.25)])
    return apply_archival_plotly_theme(
        fig,
        height=305,
        margin={"l": 46, "r": 14, "t": 26, "b": 48},
    )


def render_benchmarks_page(artifacts: dict[str, Any]) -> None:
    """Render Screen 03: Algorithm Benchmarks, Bundle Recovery, and Offline Evaluation."""
    if "bm_metric_mode" not in st.session_state:
        st.session_state["bm_metric_mode"] = "Runtime (ms)"
    if "bm_k_choice" not in st.session_state:
        st.session_state["bm_k_choice"] = "All k"

    sensitivity_df: pd.DataFrame = artifacts["support_sensitivity"]
    bundle_recovery: dict[str, Any] = artifacts["bundle_recovery"]
    eval_df: pd.DataFrame = artifacts["evaluation_results"]

    max_speedup = float(sensitivity_df["speedup_factor"].max()) if not sensitivity_df.empty else 0.0
    mean_speedup = float(sensitivity_df["speedup_factor"].mean()) if not sensitivity_df.empty else 0.0
    rec_count = int(bundle_recovery.get("recovered_count", 0))
    total_bundles = int(bundle_recovery.get("total_bundles", 6))
    rec_pct = float(bundle_recovery.get("recovery_rate", 0.0)) * 100.0

    if not eval_df.empty:
        best_hr_idx = eval_df["hit_rate_at_5"].idxmax()
        best_hr5 = float(eval_df.loc[best_hr_idx, "hit_rate_at_5"])
        best_hr_model = str(eval_df.loc[best_hr_idx, "model"])
        best_cov_idx = eval_df["coverage_at_5"].idxmax()
        best_cov5 = float(eval_df.loc[best_cov_idx, "coverage_at_5"])
        best_cov_model = str(eval_df.loc[best_cov_idx, "model"])
    else:
        best_hr5, best_hr_model = 0.0, "N/A"
        best_cov5, best_cov_model = 0.0, "N/A"

    # Top 4-Column Hairline KPI Ticker Strip
    st.markdown(
        clean_html(f"""
        <div class="fl-kpi-grid">
            <div class="fl-kpi-cell">
                <div class="fl-kpi-label">FP-GROWTH SPEEDUP</div>
                <div class="fl-kpi-value">{max_speedup:.2f}x</div>
                <div class="fl-kpi-sub">Peak speedup (avg {mean_speedup:.2f}x over Apriori)</div>
            </div>
            <div class="fl-kpi-cell">
                <div class="fl-kpi-label">BUNDLE RECOVERY</div>
                <div class="fl-kpi-value">{rec_count}/{total_bundles} ({rec_pct:.0f}%)</div>
                <div class="fl-kpi-sub">Planted seasonal &amp; year-round packs</div>
            </div>
            <div class="fl-kpi-cell">
                <div class="fl-kpi-label">BEST HIT RATE@5</div>
                <div class="fl-kpi-value">{best_hr5 * 100:.1f}%</div>
                <div class="fl-kpi-sub">Lead model: {html.escape(best_hr_model)}</div>
            </div>
            <div class="fl-kpi-cell">
                <div class="fl-kpi-label">CATALOGUE COVERAGE</div>
                <div class="fl-kpi-value">{best_cov5 * 100:.1f}%</div>
                <div class="fl-kpi-sub">At k=5 ({html.escape(best_cov_model)})</div>
            </div>
        </div>
        """),
        unsafe_allow_html=True,
    )

    # Upper Two-Column Split (55 / 45)
    col_bench, col_recovery = st.columns([0.55, 0.45], gap="medium")

    with col_bench:
        with st.container(border=True):
            st.markdown(
                clean_html("""
                <div class="fl-chart-title">Apriori vs. FP-Growth Runtime Sensitivity</div>
                <div class="fl-chart-sub">MIN_SUPPORT GRID: 0.01, 0.02, 0.03, 0.05</div>
                """),
                unsafe_allow_html=True,
            )
            m_cols = st.columns(len(BENCH_METRIC_OPTIONS), gap="small")
            for m_col, m_opt in zip(m_cols, BENCH_METRIC_OPTIONS):
                is_sel = st.session_state["bm_metric_mode"] == m_opt
                with m_col:
                    if st.button(
                        m_opt,
                        key=f"bm_mode_{m_opt}",
                        type="primary" if is_sel else "secondary",
                        use_container_width=True,
                    ):
                        st.session_state["bm_metric_mode"] = m_opt
                        st.rerun()

            st.plotly_chart(
                _build_apriori_fpgrowth_chart(sensitivity_df, str(st.session_state["bm_metric_mode"])),
                use_container_width=True,
                config=PLOTLY_CONFIG,
            )

    with col_recovery:
        with st.container(border=True):
            st.markdown(
                clean_html("""
                <div class="fl-chart-title">Planted Bundle Recovery Scorecard</div>
                <div class="fl-chart-sub">VERIFICATION AGAINST 6 HIDDEN SYNTHETIC BUNDLES</div>
                """),
                unsafe_allow_html=True,
            )
            bundle_rows: list[str] = []
            for b in bundle_recovery.get("bundles", []):
                is_rec = bool(b.get("recovered", False))
                status_cls = "fl-status-pass" if is_rec else "fl-status-warn"
                status_lbl = "RECOVERED" if is_rec else "MISSED"
                top_lift = b.get("top_lift")
                lift_str = f"{float(top_lift):.2f}x" if top_lift is not None else "N/A"
                prob_str = f"{float(b.get('prob', 0.0)) * 100:.0f}%"
                bundle_rows.append(
                    "<tr>"
                    f'<td><strong>{html.escape(str(b["bundle_name"]))}</strong></td>'
                    f'<td class="fl-mono">{html.escape(str(b["scope"]))}</td>'
                    f'<td class="fl-mono">{prob_str}</td>'
                    f'<td class="fl-mono">{lift_str}</td>'
                    f'<td class="{status_cls}">{status_lbl}</td>'
                    "</tr>"
                )

            scorecard_html = (
                '<table class="fl-ledger-table">'
                '<thead><tr><th>Planted Bundle</th><th>Scope</th><th>Prob</th><th>Top Lift</th><th>Status</th></tr></thead>'
                f'<tbody>{"".join(bundle_rows)}</tbody></table>'
                '<div class="fl-mono" style="font-size:0.71rem; color:#575046; margin-top:0.65rem;">'
                'Peak-Only bundles verified on Peak rules (Mar, Apr, Aug, Sep); Year-Round bundles verified on Global/Off-Peak rules.'
                '</div>'
            )
            st.markdown(scorecard_html, unsafe_allow_html=True)

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # Lower Full-Width Panel: Offline Evaluation
    with st.container(border=True):
        hdr_left, hdr_right = st.columns([0.62, 0.38], vertical_alignment="center")
        with hdr_left:
            st.markdown(
                clean_html("""
                <div class="fl-chart-title">Offline Evaluation Results: 80/20 Chronological Split, Leave-One-Out</div>
                <div class="fl-chart-sub">ZERO DATA LEAKAGE | MODELS FIT STRICTLY ON EARLIEST 80% BASKETS</div>
                """),
                unsafe_allow_html=True,
            )
        with hdr_right:
            k_cols = st.columns(len(K_OPTIONS), gap="small")
            for k_col, k_opt in zip(k_cols, K_OPTIONS):
                is_sel = st.session_state["bm_k_choice"] == k_opt
                with k_col:
                    if st.button(
                        k_opt,
                        key=f"bm_k_{k_opt}",
                        type="primary" if is_sel else "secondary",
                        use_container_width=True,
                    ):
                        st.session_state["bm_k_choice"] = k_opt
                        st.rerun()

        k_choice = str(st.session_state["bm_k_choice"])
        ev_chart_col, ev_table_col = st.columns([0.42, 0.58], gap="medium", vertical_alignment="center")

        with ev_chart_col:
            st.plotly_chart(
                _build_eval_bar_chart(eval_df, k_choice),
                use_container_width=True,
                config=PLOTLY_CONFIG,
            )

        with ev_table_col:
            if eval_df.empty:
                st.markdown("No offline evaluation results found.")
            else:
                sort_col = (
                    "hit_rate_at_1"
                    if k_choice == "k = 1"
                    else "hit_rate_at_3"
                    if k_choice == "k = 3"
                    else "hit_rate_at_5"
                )
                winner_model = str(eval_df.loc[eval_df[sort_col].idxmax(), "model"])

                if k_choice == "All k":
                    headers = ["Model", "Hit@1", "Hit@3", "Hit@5", "Prec@5", "Coverage"]
                    row_html_list: list[str] = []
                    for r in eval_df.itertuples(index=False):
                        tr_cls = ' class="fl-winner-row"' if r.model == winner_model else ""
                        row_html_list.append(
                            f"<tr{tr_cls}>"
                            f"<td>{html.escape(str(r.model))}</td>"
                            f'<td class="fl-mono">{r.hit_rate_at_1:.4f}</td>'
                            f'<td class="fl-mono">{r.hit_rate_at_3:.4f}</td>'
                            f'<td class="fl-mono">{r.hit_rate_at_5:.4f}</td>'
                            f'<td class="fl-mono">{r.precision_at_5:.4f}</td>'
                            f'<td class="fl-mono">{r.coverage_at_5 * 100:.1f}%</td>'
                            "</tr>"
                        )
                else:
                    k_num = 1 if k_choice == "k = 1" else (3 if k_choice == "k = 3" else 5)
                    headers = ["Model", f"Hit@{k_num}", f"Prec@{k_num}", f"Coverage@{k_num}", "Test Baskets"]
                    row_html_list = []
                    for r in eval_df.itertuples(index=False):
                        tr_cls = ' class="fl-winner-row"' if r.model == winner_model else ""
                        hr_val = float(getattr(r, f"hit_rate_at_{k_num}"))
                        pr_val = float(getattr(r, f"precision_at_{k_num}"))
                        cv_val = float(getattr(r, f"coverage_at_{k_num}"))
                        row_html_list.append(
                            f"<tr{tr_cls}>"
                            f"<td>{html.escape(str(r.model))}</td>"
                            f'<td class="fl-mono">{hr_val:.4f}</td>'
                            f'<td class="fl-mono">{pr_val:.4f}</td>'
                            f'<td class="fl-mono">{cv_val * 100:.1f}%</td>'
                            f'<td class="fl-mono">{int(r.test_baskets):,}</td>'
                            "</tr>"
                        )

                thead = "".join(f"<th>{h}</th>" for h in headers)
                eval_table_html = (
                    f'<table class="fl-ledger-table"><thead><tr>{thead}</tr></thead>'
                    f'<tbody>{"".join(row_html_list)}</tbody></table>'
                    f'<div class="fl-mono" style="font-size:0.71rem; color:#575046; margin-top:0.55rem;">'
                    f'Highlighted row denotes highest {sort_col.replace("_", " ").upper()} winner: {html.escape(winner_model)}.'
                    f'</div>'
                )
                st.markdown(eval_table_html, unsafe_allow_html=True)


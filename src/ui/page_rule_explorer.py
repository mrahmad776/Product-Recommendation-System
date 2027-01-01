"""Screen 02: Simplified Association Rule Explorer (Support & Confidence Sliders + Table)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.ui.styles import clean_html


def render_rule_explorer_page(artifacts: dict[str, Any]) -> None:
    """Render Screen 02: Clean Rule Explorer with Minimum Support & Confidence sliders."""
    rules_global: pd.DataFrame = artifacts["rules_global"]

    with st.container(border=True):
        col_search, col_count = st.columns([0.68, 0.32], vertical_alignment="center")
        with col_search:
            search_query = st.text_input(
                "Search product",
                placeholder="Search by product name (e.g., Backpack, Sketchbook, Pen)...",
                key="re_search_input",
                label_visibility="collapsed",
            )

        sl_sup, sl_conf = st.columns(2, gap="large")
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

        if not rules_global.empty:
            filtered = rules_global.loc[
                (rules_global["support"] >= min_support)
                & (rules_global["confidence"] >= min_confidence)
                & (rules_global["lift"] > 1.0)
            ].copy()
            if search_query.strip():
                q = search_query.strip().lower()
                mask = (
                    filtered["antecedents_str"].astype(str).str.lower().str.contains(q, regex=False)
                    | filtered["consequents_str"].astype(str).str.lower().str.contains(q, regex=False)
                )
                filtered = filtered.loc[mask].copy()
            filtered = filtered.sort_values(["lift", "confidence"], ascending=[False, False])
        else:
            filtered = rules_global.copy()

        with col_count:
            st.markdown(
                clean_html(f"""
                <div style="text-align:right; font-family:'IBM Plex Mono', monospace; font-size:0.85rem; color:#1C1915;">
                    <strong>{len(filtered):,}</strong> matching rules (Lift &gt; 1.0)
                </div>
                """),
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    st.markdown(
        clean_html("""
        <div class="fl-section-kicker">MINED ASSOCIATION LEDGER</div>
        <div class="fl-section-head">Association Rules (If Customer Buys -&gt; Also Buys)</div>
        """),
        unsafe_allow_html=True,
    )

    if filtered.empty:
        with st.container(border=True):
            st.markdown("No rules match the current Minimum Support, Minimum Confidence, and search filter.")
        return

    display_df = filtered[
        [
            "antecedents_str",
            "consequents_str",
            "support",
            "confidence",
            "lift",
            "plain_insight",
        ]
    ].rename(
        columns={
            "antecedents_str": "If Customer Buys",
            "consequents_str": "Also Buys",
            "support": "Support",
            "confidence": "Confidence",
            "lift": "Lift",
            "plain_insight": "Plain-Language Meaning",
        }
    )

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        height=460,
        column_config={
            "Support": st.column_config.NumberColumn(format="%.4f"),
            "Confidence": st.column_config.NumberColumn(format="%.4f"),
            "Lift": st.column_config.NumberColumn(format="%.2f"),
        },
    )

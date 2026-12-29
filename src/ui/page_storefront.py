"""Screen 01: Storefront Cart Simulator connected live to backend recommenders."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import streamlit as st

from src.config import PEAK_MONTHS
from src.ui.components import trigger_skeleton
from src.ui.styles import clean_html

MONTH_NAMES: list[str] = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

MODEL_OPTIONS: list[str] = [
    "Season-Aware Rules",
    "Global Rules",
    "Cosine Similarity",
    "Popularity",
]

CART_PRESETS: dict[str, list[str]] = {
    "Back-to-School Parent": ["School Backpack", "Geometry Box"],
    "Exam Prep Student": ["Exam Past Papers Guide", "Highlighter Set"],
    "Art Hobbyist": ["A4 Sketchbook", "Acrylic Paint Set"],
    "Weekend Reader": ["Classic Fiction Novel", "Magnetic Bookmark"],
}


def _init_storefront_state() -> None:
    """Initialize default session state for Screen 01."""
    if "sf_month_idx" not in st.session_state:
        st.session_state["sf_month_idx"] = 7  # August (Peak Season default)
    if "sf_model" not in st.session_state:
        st.session_state["sf_model"] = "Season-Aware Rules"
    if "sf_br_enabled" not in st.session_state:
        st.session_state["sf_br_enabled"] = True
    if "sf_active_preset" not in st.session_state:
        st.session_state["sf_active_preset"] = "Back-to-School Parent"
    if "cart" not in st.session_state:
        st.session_state["cart"] = list(CART_PRESETS["Back-to-School Parent"])


def _render_evidence_chips(rec: dict[str, Any]) -> str:
    """Render monospace statistical evidence chips for a recommendation row."""
    chips: list[str] = []
    if rec["lift"] is not None and rec["confidence"] is not None and rec["support"] is not None:
        chips.append(f'<span class="fl-chip-lift">LIFT {rec["lift"]:.2f}x</span>')
        chips.append(f'<span class="fl-chip-metric">CONF {rec["confidence"]:.2f}</span>')
        chips.append(f'<span class="fl-chip-metric">SUPP {rec["support"]:.3f}</span>')
    elif rec["similarity"] is not None:
        chip_cls = "fl-chip-fallback" if rec["is_fallback"] else "fl-chip-metric"
        chips.append(f'<span class="{chip_cls}">COSINE {rec["similarity"]:.2f}</span>')
    else:
        supp_val = rec["support"] if rec["support"] is not None else rec["score"]
        chip_cls = "fl-chip-fallback" if rec["is_fallback"] else "fl-chip-metric"
        chips.append(f'<span class="{chip_cls}">POP {supp_val * 100:.1f}%</span>')

    if rec["is_fallback"]:
        chips.append('<span class="fl-chip-fallback">FALLBACK (BR-06)</span>')
    return "".join(chips)


def render_storefront_page(
    artifacts: dict[str, Any],
    recommenders: dict[str, Any],
) -> None:
    """Render Screen 01: Interactive Storefront Cart Simulator."""
    _init_storefront_state()
    catalogue_df: pd.DataFrame = artifacts["catalogue"]
    meta_by_name = {
        str(row["product_name"]): {
            "product_id": str(row["product_id"]),
            "category": str(row["category"]),
            "price": float(row["price"]),
        }
        for _, row in catalogue_df.iterrows()
    }

    # Top Control Strip (real bordered archival container)
    with st.container(border=True):
        ctrl_month, ctrl_badge, ctrl_models, ctrl_br = st.columns(
            [0.14, 0.22, 0.46, 0.18],
            vertical_alignment="center",
        )

        with ctrl_month:
            selected_month_name = st.selectbox(
                "Active Month",
                options=MONTH_NAMES,
                index=int(st.session_state["sf_month_idx"]),
                key="sf_month_select",
                label_visibility="collapsed",
            )
            new_month_idx = MONTH_NAMES.index(selected_month_name)
            if new_month_idx != st.session_state["sf_month_idx"]:
                st.session_state["sf_month_idx"] = new_month_idx
                trigger_skeleton()
                st.rerun()

        active_month_num = int(st.session_state["sf_month_idx"]) + 1
        is_peak = active_month_num in PEAK_MONTHS

        with ctrl_badge:
            if is_peak:
                st.markdown(
                    '<span class="fl-badge-peak">PEAK SEASON: BACK-TO-SCHOOL</span>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<span class="fl-badge-offpeak">OFF-PEAK SEASON</span>',
                    unsafe_allow_html=True,
                )

        with ctrl_models:
            model_cols = st.columns([0.30, 0.22, 0.28, 0.20], gap="small")
            for m_col, m_name in zip(model_cols, MODEL_OPTIONS):
                is_sel = st.session_state["sf_model"] == m_name
                with m_col:
                    if st.button(
                        m_name,
                        key=f"sf_model_btn_{m_name}",
                        type="primary" if is_sel else "secondary",
                        use_container_width=True,
                    ):
                        if not is_sel:
                            st.session_state["sf_model"] = m_name
                            trigger_skeleton()
                            st.rerun()

        with ctrl_br:
            br_label = (
                "Business Rules (6): ON"
                if st.session_state["sf_br_enabled"]
                else "Business Rules (6): OFF"
            )
            toggled = st.toggle(
                br_label,
                value=bool(st.session_state["sf_br_enabled"]),
                key="sf_br_toggle",
            )
            if toggled != st.session_state["sf_br_enabled"]:
                st.session_state["sf_br_enabled"] = toggled
                trigger_skeleton()
                st.rerun()

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # Asymmetric Two-Column Workbench
    col_cart, col_recs = st.columns([0.38, 0.62], gap="large")

    # Left Column: Customer Shopping Cart
    with col_cart:
        st.markdown(
            clean_html("""
            <div class="fl-section-kicker">SHOPPER BASKET WORKBENCH</div>
            <div class="fl-section-head">Customer Shopping Cart</div>
            """),
            unsafe_allow_html=True,
        )

        # 2x2 Grid of Preset Buttons
        preset_names = list(CART_PRESETS.keys())
        for row_start in (0, 2):
            p_cols = st.columns(2, gap="small")
            for p_col, preset_name in zip(p_cols, preset_names[row_start : row_start + 2]):
                is_active_preset = st.session_state.get("sf_active_preset") == preset_name
                with p_col:
                    if st.button(
                        preset_name,
                        key=f"preset_{preset_name}",
                        type="primary" if is_active_preset else "secondary",
                        use_container_width=True,
                    ):
                        st.session_state["cart"] = list(CART_PRESETS[preset_name])
                        st.session_state["sf_active_preset"] = preset_name
                        trigger_skeleton()
                        st.rerun()

        st.markdown("<div style='height:0.45rem;'></div>", unsafe_allow_html=True)

        # Searchable SKU selector
        available_skus = [
            f"{row['product_id']} | {row['product_name']} (${float(row['price']):.2f})"
            for _, row in catalogue_df.sort_values("product_id").iterrows()
            if str(row["product_name"]) not in st.session_state["cart"]
        ]
        placeholder_opt = "Add stationery item from 60 SKUs..."
        sel_col, add_col = st.columns([0.76, 0.24], gap="small", vertical_alignment="center")
        with sel_col:
            picked = st.selectbox(
                "Add item",
                options=[placeholder_opt] + available_skus,
                index=0,
                key="sf_add_sku_select",
                label_visibility="collapsed",
            )
        with add_col:
            st.markdown('<span class="fl-marker fl-add-mark"></span>', unsafe_allow_html=True)
            if st.button("+ Add", key="sf_manual_add_btn", use_container_width=True):
                if picked != placeholder_opt:
                    prod_name = picked.split(" | ")[1].rsplit(" ($", 1)[0].strip()
                    if prod_name not in st.session_state["cart"]:
                        st.session_state["cart"].append(prod_name)
                        st.session_state["sf_active_preset"] = None
                        st.rerun()

        st.markdown("<div style='height:0.45rem;'></div>", unsafe_allow_html=True)

        # Flat Cart Ledger Header
        st.markdown(
            clean_html("""
            <div class="fl-cart-header">
                <div style="display:grid; grid-template-columns: 0.21fr 0.45fr 0.16fr 0.18fr;">
                    <span>SKU</span>
                    <span>ITEM &amp; CATEGORY</span>
                    <span style="text-align:right;">PRICE</span>
                    <span style="text-align:right;">ACTION</span>
                </div>
            </div>
            """),
            unsafe_allow_html=True,
        )

        cart_items: list[str] = list(st.session_state["cart"])
        subtotal = 0.0

        if not cart_items:
            st.markdown(
                '<div class="fl-cart-empty">Basket is empty. Select a preset or add an item from the 60-SKU catalogue.</div>',
                unsafe_allow_html=True,
            )
        else:
            for item_name in cart_items:
                meta = meta_by_name.get(item_name)
                if not meta:
                    continue
                subtotal += meta["price"]
                r_sku, r_item, r_price, r_act = st.columns(
                    [0.21, 0.45, 0.16, 0.18],
                    vertical_alignment="center",
                )
                with r_sku:
                    st.markdown(
                        f'<span class="fl-mono" style="font-size:0.78rem;">{html.escape(meta["product_id"])}</span>',
                        unsafe_allow_html=True,
                    )
                with r_item:
                    st.markdown(
                        clean_html(f"""
                        <div style="font-weight:600; font-size:0.86rem;">{html.escape(item_name)}</div>
                        <div style="font-size:0.72rem; color:#575046;">{html.escape(meta["category"])}</div>
                        """),
                        unsafe_allow_html=True,
                    )
                with r_price:
                    st.markdown(
                        f'<div class="fl-mono" style="text-align:right; font-size:0.84rem;">${meta["price"]:.2f}</div>',
                        unsafe_allow_html=True,
                    )
                with r_act:
                    st.markdown('<span class="fl-marker fl-remove-mark"></span>', unsafe_allow_html=True)
                    if st.button("Remove", key=f"rm_{meta['product_id']}", use_container_width=True):
                        st.session_state["cart"] = [x for x in st.session_state["cart"] if x != item_name]
                        st.session_state["sf_active_preset"] = None
                        st.rerun()
                st.markdown('<hr class="fl-row-rule">', unsafe_allow_html=True)

        # Cart Subtotal Hairline Footer
        st.markdown(
            clean_html(f"""
            <div class="fl-cart-footer">
                <span class="fl-mono" style="font-size:0.77rem; color:#575046;">
                    {len(cart_items)} ITEM(S) IN CART
                </span>
                <span class="fl-mono" style="font-size:0.95rem; font-weight:600; color:#1C1915;">
                    SUBTOTAL ${subtotal:.2f}
                </span>
            </div>
            """),
            unsafe_allow_html=True,
        )

        if cart_items:
            st.markdown("<div style='height:0.45rem;'></div>", unsafe_allow_html=True)
            if st.button("Clear Cart", key="sf_clear_cart_btn", use_container_width=True):
                st.session_state["cart"] = []
                st.session_state["sf_active_preset"] = None
                st.rerun()

    # Right Column: Top 5 Recommended Add-Ons
    with col_recs:
        active_model_name = str(st.session_state["sf_model"])
        apply_br = bool(st.session_state["sf_br_enabled"])
        model = recommenders[active_model_name]

        recommendations, audit = model.recommend(
            basket_items=cart_items,
            top_k=5,
            month=active_month_num,
            apply_business_rules=apply_br,
        )

        st.markdown(
            clean_html(f"""
            <div class="fl-section-kicker">LIVE ENGINE OUTPUT | {html.escape(active_model_name.upper())} | {selected_month_name.upper()}</div>
            <div class="fl-section-head">Top 5 Recommended Add-Ons</div>
            """),
            unsafe_allow_html=True,
        )

        if not recommendations:
            with st.container(border=True):
                st.markdown(
                    "No direct recommendations matched the current filter state. "
                    "Add an item to the cart or turn Business Rules ON to activate BR-06 cold-start fallback."
                )
        else:
            for rec in recommendations:
                rank_str = f"{int(rec['rank']):02d}"
                prod_name = str(rec["product_name"])
                prod_id = str(rec["product_id"])
                category = str(rec["category"])
                price = float(rec["price"])
                insight = str(rec["plain_insight"])
                chips_html = _render_evidence_chips(rec)

                c_rank, c_body, c_btn = st.columns([0.07, 0.77, 0.16], vertical_alignment="center")
                with c_rank:
                    st.markdown(f'<div class="fl-rec-rank">{rank_str}</div>', unsafe_allow_html=True)
                with c_body:
                    st.markdown(
                        clean_html(f"""
                        <div>
                            <span class="fl-rec-name">{html.escape(prod_name)}</span>
                            <span class="fl-rec-price"> (${price:.2f})</span>
                            <span class="fl-mono" style="font-size:0.71rem; color:#575046; margin-left:0.4rem;">
                                {html.escape(prod_id)} | {html.escape(category)}
                            </span>
                        </div>
                        <div class="fl-rec-insight">{html.escape(insight)}</div>
                        <div>{chips_html}</div>
                        """),
                        unsafe_allow_html=True,
                    )
                with c_btn:
                    st.markdown('<span class="fl-marker fl-add-mark"></span>', unsafe_allow_html=True)
                    if st.button("+ Add", key=f"rec_add_{prod_id}_{rank_str}", use_container_width=True):
                        if prod_name not in st.session_state["cart"]:
                            st.session_state["cart"].append(prod_name)
                            st.session_state["sf_active_preset"] = None
                            st.rerun()

                st.markdown('<hr class="fl-row-rule">', unsafe_allow_html=True)

        # Expandable Business Rules Audit Bar
        status_label = (
            "Business Rules Audit (BR-01 to BR-06: APPLIED)   |   Live Engine Ready"
            if apply_br
            else "Business Rules Audit (BR-01 to BR-06: BYPASSED)   |   Live Engine Ready"
        )
        with st.expander(status_label, expanded=False):
            if not apply_br:
                st.markdown(
                    '<div class="fl-mono" style="font-size:0.78rem; color:#9A3412;">'
                    'BYPASSED: BusinessRulesEngine is turned OFF. Raw model candidates are shown without '
                    'BR-01 quality gating, BR-04 off-peak suppression, BR-05 category diversity cap, or BR-06 fallback.'
                    '</div>',
                    unsafe_allow_html=True,
                )
            else:
                rows_html: list[str] = []
                for entry in audit:
                    state_txt = "TRIGGERED" if entry["applied"] else "PASSED"
                    state_cls = "fl-status-warn" if entry["applied"] else "fl-status-pass"
                    rows_html.append(
                        f'<tr>'
                        f'<td class="fl-mono">{html.escape(str(entry["rule_id"]))}</td>'
                        f'<td>{html.escape(str(entry["rule_name"]))}</td>'
                        f'<td class="{state_cls}">{state_txt}</td>'
                        f'<td>{html.escape(str(entry["detail"]))}</td>'
                        f'</tr>'
                    )
                table_html = (
                    '<table class="fl-ledger-table">'
                    '<thead><tr><th>Rule</th><th>Name</th><th>Status</th><th>Audit Detail</th></tr></thead>'
                    f'<tbody>{"".join(rows_html)}</tbody></table>'
                )
                st.markdown(table_html, unsafe_allow_html=True)

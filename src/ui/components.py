"""Shared editorial shell components: masthead, navigation, footer, skeletons."""

from __future__ import annotations

import html
import time
from typing import Any

import streamlit as st

from src.config import BRAND_NAME, SEED
from src.pipeline import run_pipeline
from src.ui.data_loader import clear_all_caches, missing_artifact_paths
from src.ui.styles import clean_html

NAV_TABS: list[tuple[str, str]] = [
    ("storefront", "01 Storefront"),
    ("rule_explorer", "02 Rule Explorer"),
    ("analytics", "03 Shop EDA"),
]

OPEN_BOOK_SVG: str = (
    '<svg width="26" height="22" viewBox="0 0 26 22" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<path d="M13 4.2C10.4 2.4 6.2 2.0 2.0 3.0V18.4C6.2 17.4 10.4 17.8 13 19.6'
    'C15.6 17.8 19.8 17.4 24.0 18.4V3.0C19.8 2.0 15.6 2.4 13 4.2Z" '
    'stroke="#1C1915" stroke-width="1.25" stroke-linejoin="miter"/>'
    '<line x1="13" y1="4.2" x2="13" y2="19.6" stroke="#9A3412" stroke-width="1.25"/>'
    '</svg>'
)


def trigger_skeleton() -> None:
    """Mark the next render pass to display a brief architectural skeleton."""
    st.session_state["show_skeleton"] = True


def render_skeleton(placeholder: Any, variant: str) -> None:
    """Render a brief 0.20s flat archival skeleton matching the active screen layout."""
    if not st.session_state.get("show_skeleton", False):
        return
    st.session_state["show_skeleton"] = False

    if variant == "storefront":
        markup = clean_html("""
        <div class="fl-skel-block" style="height:64px;"></div>
        <div style="display:grid; grid-template-columns: 0.38fr 0.62fr; gap: 1.5rem;">
            <div>
                <div class="fl-skel-block" style="height:82px;"></div>
                <div class="fl-skel-block" style="height:44px;"></div>
                <div class="fl-skel-block" style="height:220px;"></div>
            </div>
            <div>
                <div class="fl-skel-block" style="height:72px;"></div>
                <div class="fl-skel-block" style="height:72px;"></div>
                <div class="fl-skel-block" style="height:72px;"></div>
                <div class="fl-skel-block" style="height:72px;"></div>
                <div class="fl-skel-block" style="height:44px;"></div>
            </div>
        </div>
        """)
    elif variant == "rule_explorer":
        markup = clean_html("""
        <div class="fl-skel-block" style="height:110px;"></div>
        <div class="fl-skel-block" style="height:320px;"></div>
        """)
    else:
        markup = clean_html("""
        <div style="display:grid; grid-template-columns: 1fr 1fr; gap: 1rem;">
            <div class="fl-skel-block" style="height:260px;"></div>
            <div class="fl-skel-block" style="height:260px;"></div>
            <div class="fl-skel-block" style="height:260px;"></div>
            <div class="fl-skel-block" style="height:260px;"></div>
        </div>
        """)

    with placeholder.container():
        st.markdown(markup, unsafe_allow_html=True)
    time.sleep(0.20)
    placeholder.empty()


def render_masthead(
    num_baskets: int,
    num_skus: int,
    seed: int = SEED,
) -> str:
    """Render the persistent 3-zone editorial masthead and 3-tab navigation bar."""
    valid_keys = {k for k, _ in NAV_TABS}
    if st.session_state.get("active_page") not in valid_keys:
        st.session_state["active_page"] = "storefront"

    col_brand, col_nav, col_stamp = st.columns(
        [0.28, 0.46, 0.26],
        vertical_alignment="center",
    )

    with col_brand:
        brand_html = clean_html(f"""
        <div class="fl-brand-wrap">
            {OPEN_BOOK_SVG}
            <div>
                <div class="fl-brand-title">{html.escape(BRAND_NAME)}</div>
                <div class="fl-brand-sub">DS-505 | SCENARIO 05 | BOOK &amp; STATIONERY</div>
            </div>
        </div>
        """)
        st.markdown(brand_html, unsafe_allow_html=True)

    with col_nav:
        nav_cols = st.columns([0.32, 0.36, 0.32], gap="small")
        for col, (tab_key, tab_label) in zip(nav_cols, NAV_TABS):
            is_active = st.session_state["active_page"] == tab_key
            marker = "fl-nav-active-mark" if is_active else "fl-nav-inactive-mark"
            with col:
                st.markdown(f'<span class="fl-marker {marker}"></span>', unsafe_allow_html=True)
                if st.button(tab_label, key=f"nav_{tab_key}", use_container_width=True):
                    if not is_active:
                        st.session_state["active_page"] = tab_key
                        trigger_skeleton()
                        st.rerun()

    with col_stamp:
        stamp_text = f"{num_baskets:,} BASKETS | {num_skus} SKUS | SEED {seed}"
        st.markdown(
            f'<div style="text-align:right;"><span class="fl-stamp">{stamp_text}</span></div>',
            unsafe_allow_html=True,
        )

    st.markdown('<hr class="fl-masthead-rule">', unsafe_allow_html=True)
    return str(st.session_state["active_page"])


def render_footer() -> None:
    """Render a clean single-line editorial footer."""
    st.markdown('<hr class="fl-footer-rule">', unsafe_allow_html=True)
    st.markdown(
        '<div class="fl-footer-text">'
        'FolioLedger Market Basket System | MNS University of Agriculture, Multan | '
        'UCI Dataset: Chen, D. (2015), CC BY 4.0'
        '</div>',
        unsafe_allow_html=True,
    )


def render_missing_artifacts_guard() -> None:
    """Render an archival setup screen when backend artifacts are missing."""
    missing = missing_artifact_paths()
    missing_list = chr(10).join(f"- `{p.as_posix()}`" for p in missing)

    with st.container(border=True):
        st.markdown(
            clean_html("""
            <div class="fl-section-kicker">SETUP REQUIRED | BACKEND ARTIFACTS NOT FOUND</div>
            <div class="fl-section-head">FolioLedger Pipeline Initialization</div>
            <p style="color:#575046; margin-bottom:0.65rem;">
                One or more required data mining artifacts are missing from <code>data/</code>
                or <code>outputs/artifacts/</code>. Run the backend pipeline below to generate
                the catalogue, baskets, rules, and similarity matrix.
            </p>
            """),
            unsafe_allow_html=True,
        )
        with st.expander(f"Inspect Missing Paths ({len(missing)} file(s))", expanded=False):
            st.markdown(missing_list)
        if st.button("Run Data Mining Pipeline Now", type="primary", key="run_pipeline_now_btn"):
            with st.spinner("Executing FolioLedger backend pipeline (SEED=42)..."):
                run_pipeline(run_uci=True)
                clear_all_caches()
            st.rerun()

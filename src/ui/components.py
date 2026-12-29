"""Shared editorial shell components: masthead, navigation, footer, modals, skeletons."""

from __future__ import annotations

import html
import time
from typing import Any

import streamlit as st

from src.config import BRAND_NAME, SEED, UCI_CITATION
from src.pipeline import run_pipeline
from src.ui.data_loader import clear_all_caches, missing_artifact_paths
from src.ui.styles import clean_html

NAV_TABS: list[tuple[str, str]] = [
    ("storefront", "01 Storefront"),
    ("rule_explorer", "02 Rule Explorer"),
    ("benchmarks", "03 Benchmarks"),
    ("analytics", "04 Analytics & UCI"),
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
        <div class="fl-skel-block" style="height:82px;"></div>
        <div style="display:grid; grid-template-columns: 1fr 1fr; gap: 1rem;">
            <div class="fl-skel-block" style="height:320px;"></div>
            <div class="fl-skel-block" style="height:320px;"></div>
        </div>
        <div class="fl-skel-block" style="height:180px;"></div>
        """)
    elif variant == "benchmarks":
        markup = clean_html("""
        <div class="fl-skel-block" style="height:82px;"></div>
        <div style="display:grid; grid-template-columns: 0.55fr 0.45fr; gap: 1rem;">
            <div class="fl-skel-block" style="height:320px;"></div>
            <div class="fl-skel-block" style="height:320px;"></div>
        </div>
        <div class="fl-skel-block" style="height:280px;"></div>
        """)
    else:
        markup = clean_html("""
        <div class="fl-skel-block" style="height:44px;"></div>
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
    """Render the persistent 3-zone editorial masthead and 4-tab navigation bar."""
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "storefront"

    col_brand, col_nav, col_stamp = st.columns(
        [0.26, 0.52, 0.22],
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
        nav_cols = st.columns([0.22, 0.25, 0.23, 0.30], gap="small")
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


@st.dialog("Terms of Service: FolioLedger Academic System")
def _open_terms_dialog() -> None:
    """Display native archival Terms of Service modal."""
    st.markdown(
        f"""
        **01. Coursework Scope**  
        {BRAND_NAME} is an academic data mining prototype built for **DS-505 Data Mining**
        at MNS University of Agriculture, Multan (Scenario 5: Book and Stationery Shop). It is
        intended solely for educational evaluation, algorithmic benchmarking, and interactive demonstration.

        **02. Synthetic Transaction Disclaimer**  
        Primary store transactions (6,000 baskets across 60 SKUs and 12 months) are deterministically
        generated using `SEED = {SEED}` and represent simulated book and stationery retail activity,
        not real commercial sales records or live inventory pricing.

        **03. Public Dataset Attribution (CC BY 4.0)**  
        External validation utilizes the public UCI Online Retail dataset under the Creative Commons
        Attribution 4.0 International (CC BY 4.0) license:  
        `{UCI_CITATION}`

        **04. Non-Commercial Use & No Warranty**  
        Recommendations, lift figures, and business rules (`BR-01` through `BR-06`) are supplied
        without commercial warranty. Do not deploy directly to production point-of-sale systems without
        re-training on verified merchant data.
        """
    )
    if st.button("Close Terms", key="close_terms_btn", type="primary"):
        st.rerun()


@st.dialog("Privacy Policy: Data Governance & Fairness")
def _open_privacy_dialog() -> None:
    """Display native archival Privacy Policy modal."""
    st.markdown(
        """
        **01. Pseudonymous Synthetic Identifiers**  
        Customer records (`CUST_0001` to `CUST_0300`) are fully synthetic pseudonyms containing zero
        personally identifiable information (PII), names, contact details, or demographic attributes.

        **02. Local Session Execution**  
        All cart selections, slider filters, and recommendation lookups execute strictly inside the
        local Streamlit Python runtime (`st.session_state`). No shopper inputs are transmitted to
        external telemetry or third-party tracking endpoints.

        **03. Algorithmic Transparency & Fairness Guardrails**  
        Every recommendation surfaces its statistical evidence (Support, Confidence, Lift, or Cosine
        Similarity) alongside a plain-language insight. Business Rules `BR-04` (Seasonal Relevance)
        and `BR-05` (Category Diversity Cap) prevent off-season Back-to-School nudging and single-category
        over-concentration.

        **04. UCI Dataset Handling**  
        The public UCI Online Retail dataset is processed locally only for aggregate invoice co-occurrence
        auditing (`Country == 'France'`) and is never linked to individual identities.
        """
    )
    if st.button("Close Privacy Policy", key="close_privacy_btn", type="primary"):
        st.rerun()


def render_footer() -> None:
    """Render the persistent editorial footer with legal modal triggers."""
    st.markdown('<hr class="fl-footer-rule">', unsafe_allow_html=True)
    left_col, right_col = st.columns([0.74, 0.26], vertical_alignment="center")

    with left_col:
        st.markdown(
            '<div class="fl-footer-text">'
            'FolioLedger Market Basket System | MNS University of Agriculture, Multan | '
            'UCI Dataset: Chen, D. (2015), CC BY 4.0'
            '</div>',
            unsafe_allow_html=True,
        )

    with right_col:
        btn_terms, btn_privacy = st.columns(2, gap="small")
        with btn_terms:
            st.markdown('<span class="fl-marker fl-footer-mark"></span>', unsafe_allow_html=True)
            if st.button("Terms of Service", key="footer_terms_btn", use_container_width=True):
                _open_terms_dialog()
        with btn_privacy:
            st.markdown('<span class="fl-marker fl-footer-mark"></span>', unsafe_allow_html=True)
            if st.button("Privacy Policy", key="footer_privacy_btn", use_container_width=True):
                _open_privacy_dialog()


def render_missing_artifacts_guard() -> None:
    """Render an archival setup screen when backend artifacts are missing."""
    missing = missing_artifact_paths()
    missing_list = "\n".join(f"- `{p.as_posix()}`" for p in missing)

    with st.container(border=True):
        st.markdown(
            clean_html("""
            <div class="fl-section-kicker">SETUP REQUIRED | BACKEND ARTIFACTS NOT FOUND</div>
            <div class="fl-section-head">FolioLedger Pipeline Initialization</div>
            <p style="color:#575046; margin-bottom:0.65rem;">
                One or more required data mining artifacts are missing from <code>data/</code>
                or <code>outputs/artifacts/</code>. Run the backend pipeline below to generate
                the 60-SKU catalogue, 6,000 baskets, Apriori/FP-Growth benchmarks, seasonal rules,
                similarity matrix, and chronological evaluation table.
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

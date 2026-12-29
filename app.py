"""Main Streamlit entrypoint for FolioLedger (4-screen Market Basket Dashboard)."""

from __future__ import annotations

import streamlit as st

from src.config import BRAND_NAME, SEED
from src.ui.components import (
    render_footer,
    render_masthead,
    render_missing_artifacts_guard,
    render_skeleton,
)
from src.ui.data_loader import artifacts_ready, load_all_artifacts, load_recommenders
from src.ui.page_analytics import render_analytics_page
from src.ui.page_benchmarks import render_benchmarks_page
from src.ui.page_rule_explorer import render_rule_explorer_page
from src.ui.page_storefront import render_storefront_page
from src.ui.styles import inject_global_styles

import logging


class _IgnoreWinSocketReset(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return "_ProactorBasePipeTransport._call_connection_lost" not in record.getMessage()


logging.getLogger("asyncio").addFilter(_IgnoreWinSocketReset())

st.set_page_config(
    page_title=f"{BRAND_NAME}: Market Basket System",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def main() -> None:
    """Render the persistent archival shell and active dashboard screen."""
    inject_global_styles()

    if not artifacts_ready():
        render_masthead(num_baskets=0, num_skus=0, seed=SEED)
        render_missing_artifacts_guard()
        render_footer()
        return

    artifacts = load_all_artifacts()
    recommenders = load_recommenders()

    num_baskets = int(artifacts["basket_matrix"].shape[0])
    num_skus = int(len(artifacts["catalogue"]))

    active_page = render_masthead(
        num_baskets=num_baskets,
        num_skus=num_skus,
        seed=SEED,
    )

    skeleton_slot = st.empty()
    render_skeleton(skeleton_slot, variant=active_page)

    if active_page == "storefront":
        render_storefront_page(artifacts, recommenders)
    elif active_page == "rule_explorer":
        render_rule_explorer_page(artifacts)
    elif active_page == "benchmarks":
        render_benchmarks_page(artifacts)
    else:
        render_analytics_page(artifacts)

    render_footer()


if __name__ == "__main__":
    main()
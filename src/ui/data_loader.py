"""Cached loaders connecting Streamlit screens live to FolioLedger backend artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.config import (
    BASKET_MATRIX_PATH,
    BUNDLE_RECOVERY_PATH,
    BUSINESS_RULES_TABLE_PATH,
    CATALOGUE_PATH,
    DATA_DICTIONARY_PATH,
    EVALUATION_RESULTS_PATH,
    PLANTED_BUNDLES_PATH,
    RULES_GLOBAL_PATH,
    RULES_OFFPEAK_PATH,
    RULES_PEAK_PATH,
    SIMILARITY_MATRIX_PATH,
    SUPPORT_SENSITIVITY_PATH,
    TEST_VERIFICATION_TABLE_PATH,
    TOP10_RULES_PATH,
    TRANSACTIONS_PATH,
    UCI_CLEANING_LOG_PATH,
    UCI_STATUS_PATH,
    UCI_TOP_RULES_PATH,
)
from src.recommenders import (
    AssociationRulesRecommender,
    ItemSimilarityRecommender,
    PopularityRecommender,
)

REQUIRED_ARTIFACT_PATHS: list[Path] = [
    CATALOGUE_PATH,
    TRANSACTIONS_PATH,
    BASKET_MATRIX_PATH,
    RULES_GLOBAL_PATH,
    RULES_PEAK_PATH,
    RULES_OFFPEAK_PATH,
    SIMILARITY_MATRIX_PATH,
    SUPPORT_SENSITIVITY_PATH,
    BUNDLE_RECOVERY_PATH,
    EVALUATION_RESULTS_PATH,
    BUSINESS_RULES_TABLE_PATH,
]


def missing_artifact_paths() -> list[Path]:
    """Return any required backend artifact paths that do not yet exist."""
    return [path for path in REQUIRED_ARTIFACT_PATHS if not path.exists()]


def artifacts_ready() -> bool:
    """Return True if all core backend artifacts are present on disk."""
    return len(missing_artifact_paths()) == 0


def _read_csv_safe(path: Path) -> pd.DataFrame:
    """Read a CSV file if it exists, otherwise return an empty DataFrame."""
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _read_json_safe(path: Path, default: Any) -> Any:
    """Read a JSON file if it exists, otherwise return the supplied default."""
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_all_artifacts() -> dict[str, Any]:
    """Load all backend CSV, Parquet, and JSON artifacts into memory."""
    catalogue = _read_csv_safe(CATALOGUE_PATH)
    transactions = _read_csv_safe(TRANSACTIONS_PATH)
    basket_matrix = pd.read_parquet(BASKET_MATRIX_PATH)
    similarity_matrix = pd.read_parquet(SIMILARITY_MATRIX_PATH)

    rules_global = _read_csv_safe(RULES_GLOBAL_PATH)
    rules_peak = _read_csv_safe(RULES_PEAK_PATH)
    rules_offpeak = _read_csv_safe(RULES_OFFPEAK_PATH)
    top10_rules = _read_csv_safe(TOP10_RULES_PATH)

    support_sensitivity = _read_csv_safe(SUPPORT_SENSITIVITY_PATH)
    bundle_recovery = _read_json_safe(
        BUNDLE_RECOVERY_PATH,
        {"recovery_rate": 0.0, "recovered_count": 0, "total_bundles": 0, "bundles": []},
    )
    planted_bundles = _read_json_safe(PLANTED_BUNDLES_PATH, [])
    evaluation_results = _read_csv_safe(EVALUATION_RESULTS_PATH)

    business_rules_table = _read_csv_safe(BUSINESS_RULES_TABLE_PATH)
    data_dictionary = _read_csv_safe(DATA_DICTIONARY_PATH)
    uci_cleaning_log = _read_csv_safe(UCI_CLEANING_LOG_PATH)
    uci_top_rules = _read_csv_safe(UCI_TOP_RULES_PATH)
    uci_status = _read_json_safe(
        UCI_STATUS_PATH,
        {"status": "not_run", "rules_count": 0},
    )
    test_verification_table = _read_csv_safe(TEST_VERIFICATION_TABLE_PATH)

    return {
        "catalogue": catalogue,
        "transactions": transactions,
        "basket_matrix": basket_matrix,
        "similarity_matrix": similarity_matrix,
        "rules_global": rules_global,
        "rules_peak": rules_peak,
        "rules_offpeak": rules_offpeak,
        "top10_rules": top10_rules,
        "support_sensitivity": support_sensitivity,
        "bundle_recovery": bundle_recovery,
        "planted_bundles": planted_bundles,
        "evaluation_results": evaluation_results,
        "business_rules_table": business_rules_table,
        "data_dictionary": data_dictionary,
        "uci_cleaning_log": uci_cleaning_log,
        "uci_top_rules": uci_top_rules,
        "uci_status": uci_status,
        "test_verification_table": test_verification_table,
    }


@st.cache_resource(show_spinner=False)
def load_recommenders() -> dict[str, Any]:
    """Instantiate and cache all 4 live recommender models from backend artifacts."""
    data = load_all_artifacts()
    catalogue = data["catalogue"]
    basket_matrix = data["basket_matrix"]
    similarity_matrix = data["similarity_matrix"]

    pop_model = PopularityRecommender(catalogue).fit(basket_matrix)
    sim_model = ItemSimilarityRecommender(
        catalogue_df=catalogue,
        popularity_fallback=pop_model,
    ).load_similarity_matrix(similarity_matrix)

    global_rules_model = AssociationRulesRecommender(
        catalogue_df=catalogue,
        rules_global=data["rules_global"],
        mode="global",
        similarity_fallback=sim_model,
        popularity_fallback=pop_model,
    )
    season_rules_model = AssociationRulesRecommender(
        catalogue_df=catalogue,
        rules_global=data["rules_global"],
        rules_peak=data["rules_peak"],
        rules_offpeak=data["rules_offpeak"],
        mode="season_aware",
        similarity_fallback=sim_model,
        popularity_fallback=pop_model,
    )

    return {
        "Season-Aware Rules": season_rules_model,
        "Global Rules": global_rules_model,
        "Cosine Similarity": sim_model,
        "Popularity": pop_model,
    }


def clear_all_caches() -> None:
    """Clear Streamlit data and resource caches after a fresh pipeline run."""
    load_all_artifacts.clear()
    load_recommenders.clear()
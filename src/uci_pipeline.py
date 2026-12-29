"""Public UCI Online Retail dataset cleaning and FP-Growth validation module.

Dataset Citation:
    Chen, D. (2015). Online Retail. UCI Machine Learning Repository,
    https://doi.org/10.24432/C5BW33.
"""

from __future__ import annotations

import inspect
import json
import logging
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth

from src.basket import build_basket_matrix
from src.config import (
    UCI_CITATION,
    UCI_CLEANING_LOG_PATH,
    UCI_CSV_PATH,
    UCI_DOWNLOAD_URL,
    UCI_STATUS_PATH,
    UCI_TOP_RULES_PATH,
    UCI_XLSX_PATH,
    ensure_directories,
)

logger = logging.getLogger(__name__)


def _safe_association_rules(
    frequent_itemsets: pd.DataFrame,
    metric: str = "lift",
    min_threshold: float = 1.0,
) -> pd.DataFrame:
    """Invoke mlxtend association_rules safely across mlxtend 0.23.x versions."""
    if frequent_itemsets.empty:
        return pd.DataFrame()
    sig = inspect.signature(association_rules)
    kwargs: dict[str, Any] = {"metric": metric, "min_threshold": min_threshold}
    if "num_itemsets" in sig.parameters:
        kwargs["num_itemsets"] = len(frequent_itemsets)
    return association_rules(frequent_itemsets, **kwargs)


def _download_uci_dataset(target_path: Path, timeout: int = 25) -> bool:
    """Attempt to download the UCI Online Retail Excel file with a clean timeout."""
    try:
        logger.info("Downloading UCI Online Retail dataset from %s", UCI_DOWNLOAD_URL)
        request = urllib.request.Request(
            UCI_DOWNLOAD_URL,
            headers={"User-Agent": "FolioLedger-DS505-Pipeline/1.0"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            content = response.read()
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_bytes(content)
        logger.info("Saved UCI dataset to %s (%d bytes)", target_path, len(content))
        return True
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        logger.warning(
            "Unable to download UCI Online Retail dataset (%s). "
            "Continuing gracefully without crashing. Citation: %s",
            exc,
            UCI_CITATION,
        )
        return False


def _load_local_uci_file() -> tuple[pd.DataFrame | None, str | None]:
    """Load local Online_Retail.xlsx or Online_Retail.csv if available."""
    if UCI_XLSX_PATH.exists():
        logger.info("Loading local UCI dataset from %s", UCI_XLSX_PATH)
        df = pd.read_excel(UCI_XLSX_PATH, engine="openpyxl")
        return df, str(UCI_XLSX_PATH)
    if UCI_CSV_PATH.exists():
        logger.info("Loading local UCI dataset from %s", UCI_CSV_PATH)
        df = pd.read_csv(UCI_CSV_PATH, encoding="latin1")
        return df, str(UCI_CSV_PATH)
    return None, None


def clean_uci_dataframe(
    raw_df: pd.DataFrame,
    country: str = "France",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute the 5-step UCI Online Retail cleaning workflow.

    Args:
        raw_df: Raw UCI Online Retail DataFrame.
        country: Target country filter (default: ``'France'``).

    Returns:
        Tuple of ``(cleaned_df, cleaning_log_df)``.
    """
    log_rows: list[dict[str, Any]] = []

    # Step 1: Raw
    df = raw_df.copy()
    raw_count = len(df)
    log_rows.append(
        {
            "step_order": 1,
            "step_name": "Raw",
            "rows_before": raw_count,
            "rows_removed": 0,
            "rows_remaining": raw_count,
        }
    )

    # Step 2: No 'C' Cancelled
    before = len(df)
    invoice_str = df["InvoiceNo"].astype(str).str.strip()
    df = df.loc[~invoice_str.str.upper().str.startswith("C")].copy()
    after = len(df)
    log_rows.append(
        {
            "step_order": 2,
            "step_name": "No 'C' Cancelled",
            "rows_before": before,
            "rows_removed": before - after,
            "rows_remaining": after,
        }
    )

    # Step 3: Valid Description
    before = len(df)
    df = df.dropna(subset=["Description"]).copy()
    df["Description"] = df["Description"].astype(str).str.strip()
    df = df.loc[df["Description"] != ""].copy()
    after = len(df)
    log_rows.append(
        {
            "step_order": 3,
            "step_name": "Valid Description",
            "rows_before": before,
            "rows_removed": before - after,
            "rows_remaining": after,
        }
    )

    # Step 4: Qty > 0 (and UnitPrice > 0)
    before = len(df)
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")
    df = df.loc[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)].copy()
    after = len(df)
    log_rows.append(
        {
            "step_order": 4,
            "step_name": "Qty > 0",
            "rows_before": before,
            "rows_removed": before - after,
            "rows_remaining": after,
        }
    )

    # Step 5: Country filter
    before = len(df)
    df["Country"] = df["Country"].astype(str).str.strip()
    df = df.loc[df["Country"] == country].copy()
    after = len(df)
    log_rows.append(
        {
            "step_order": 5,
            "step_name": f"Country {country}",
            "rows_before": before,
            "rows_removed": before - after,
            "rows_remaining": after,
        }
    )

    log_df = pd.DataFrame(log_rows)
    return df, log_df


def run_uci_validation(
    country: str = "France",
    min_support: float = 0.05,
    top_n: int = 50,
    timeout: int = 25,
) -> dict[str, Any]:
    """Run the full UCI Online Retail download, cleaning, and FP-Growth validation.

    If the UCI dataset is absent locally and cannot be downloaded, logs a warning
    and writes transparent status metadata without raising an exception.
    """
    ensure_directories()
    logger.info("Starting UCI Online Retail validation. Citation: %s", UCI_CITATION)

    raw_df, source_path = _load_local_uci_file()
    if raw_df is None:
        downloaded = _download_uci_dataset(UCI_XLSX_PATH, timeout=timeout)
        if downloaded:
            raw_df, source_path = _load_local_uci_file()

    if raw_df is None:
        status_payload: dict[str, Any] = {
            "status": "skipped_offline_or_unavailable",
            "country": country,
            "message": (
                "Online_Retail.xlsx was not found locally and could not be "
                "downloaded within the timeout. Place Online_Retail.xlsx in "
                "data/raw/ and re-run to execute live UCI validation."
            ),
            "citation": UCI_CITATION,
            "source_path": None,
            "rules_count": 0,
        }
        UCI_STATUS_PATH.write_text(json.dumps(status_payload, indent=2), encoding="utf-8")

        # Write empty schema-valid CSV files so downstream dashboards do not crash
        pd.DataFrame(
            columns=[
                "step_order",
                "step_name",
                "rows_before",
                "rows_removed",
                "rows_remaining",
            ]
        ).to_csv(UCI_CLEANING_LOG_PATH, index=False)
        pd.DataFrame(
            columns=[
                "antecedents_str",
                "consequents_str",
                "support",
                "confidence",
                "lift",
                "leverage",
                "conviction",
            ]
        ).to_csv(UCI_TOP_RULES_PATH, index=False)
        return status_payload

    cleaned_df, cleaning_log = clean_uci_dataframe(raw_df, country=country)
    cleaning_log.to_csv(UCI_CLEANING_LOG_PATH, index=False)

    if cleaned_df.empty:
        status_payload = {
            "status": "empty_after_cleaning",
            "country": country,
            "citation": UCI_CITATION,
            "source_path": source_path,
            "rules_count": 0,
        }
        UCI_STATUS_PATH.write_text(json.dumps(status_payload, indent=2), encoding="utf-8")
        pd.DataFrame(
            columns=[
                "antecedents_str",
                "consequents_str",
                "support",
                "confidence",
                "lift",
                "leverage",
                "conviction",
            ]
        ).to_csv(UCI_TOP_RULES_PATH, index=False)
        return status_payload

    cleaned_df["InvoiceNo"] = cleaned_df["InvoiceNo"].astype(str).str.strip()
    basket_matrix = build_basket_matrix(
        cleaned_df,
        basket_col="InvoiceNo",
        item_col="Description",
    )

    freq_itemsets = fpgrowth(basket_matrix, min_support=min_support, use_colnames=True)
    if freq_itemsets.empty and min_support > 0.03:
        freq_itemsets = fpgrowth(basket_matrix, min_support=0.03, use_colnames=True)

    rules = _safe_association_rules(freq_itemsets, metric="lift", min_threshold=1.0)
    if not rules.empty:
        rules = rules.loc[rules["lift"] > 1.0].copy()
        rules["antecedents_str"] = rules["antecedents"].apply(
            lambda fs: ", ".join(sorted(str(x) for x in fs))
        )
        rules["consequents_str"] = rules["consequents"].apply(
            lambda fs: ", ".join(sorted(str(x) for x in fs))
        )
        rules["conviction"] = rules["conviction"].replace([np.inf, -np.inf], 999.9999)
        rules = rules.sort_values(
            by=["lift", "confidence", "support"],
            ascending=[False, False, False],
        )
        export_cols = [
            "antecedents_str",
            "consequents_str",
            "support",
            "confidence",
            "lift",
            "leverage",
            "conviction",
        ]
        top_rules = rules[export_cols].head(top_n).round(4)
    else:
        top_rules = pd.DataFrame(
            columns=[
                "antecedents_str",
                "consequents_str",
                "support",
                "confidence",
                "lift",
                "leverage",
                "conviction",
            ]
        )

    top_rules.to_csv(UCI_TOP_RULES_PATH, index=False)

    status_payload = {
        "status": "success",
        "country": country,
        "citation": UCI_CITATION,
        "source_path": source_path,
        "baskets_cleaned": int(len(basket_matrix)),
        "unique_items": int(basket_matrix.shape[1]),
        "frequent_itemsets_count": int(len(freq_itemsets)),
        "rules_count": int(len(top_rules)),
    }
    UCI_STATUS_PATH.write_text(json.dumps(status_payload, indent=2), encoding="utf-8")
    logger.info(
        "UCI validation complete: %d baskets, %d top rules exported.",
        len(basket_matrix),
        len(top_rules),
    )
    return status_payload
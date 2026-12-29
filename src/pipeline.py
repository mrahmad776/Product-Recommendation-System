"""Master end-to-end execution pipeline for the FolioLedger backend."""

from __future__ import annotations

import argparse
import logging
from typing import Any

from src.basket import build_basket_matrix, generate_eda_figures, save_basket_matrix
from src.config import BRAND_NAME, SEED, ensure_directories
from src.evaluation import run_offline_evaluation
from src.generator import generate_and_save_all
from src.mining import run_mining_suite
from src.recommenders import (
    ItemSimilarityRecommender,
    PopularityRecommender,
    export_business_rules_table,
)
from src.uci_pipeline import run_uci_validation

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def run_pipeline(run_uci: bool = True) -> dict[str, Any]:
    """Execute the complete FolioLedger data mining and recommendation pipeline.

    Args:
        run_uci: Whether to run the public UCI Online Retail cleaning & validation step.

    Returns:
        Summary dictionary containing artifact counts and evaluation results.
    """
    logger.info("Initializing %s pipeline (SEED=%d)...", BRAND_NAME, SEED)
    ensure_directories()

    # Step 1: Generate deterministic synthetic data
    logger.info("Step 1/6: Generating synthetic Book & Stationery Shop dataset...")
    catalogue, transactions, bundles = generate_and_save_all()
    mean_basket_size = float(
        transactions.groupby("basket_id")["product_name"].nunique().mean()
    )
    logger.info(
        "Generated %d SKUs, %d baskets, %d line items (mean basket size: %.2f).",
        len(catalogue),
        transactions["basket_id"].nunique(),
        len(transactions),
        mean_basket_size,
    )

    # Step 2: Build basket matrix & EDA figures
    logger.info("Step 2/6: Building boolean basket matrix and 300-DPI EDA figures...")
    basket_matrix = build_basket_matrix(transactions)
    save_basket_matrix(basket_matrix)
    figure_paths = generate_eda_figures(transactions, basket_matrix)
    logger.info("Saved basket matrix %s and %d EDA figures.", basket_matrix.shape, len(figure_paths))

    # Step 3: Apriori vs FP-Growth, Seasonal Rules, Top 10 Rules, Bundle Recovery
    logger.info("Step 3/6: Running Apriori vs. FP-Growth benchmark and seasonal rule mining...")
    mining_outputs = run_mining_suite(transactions, basket_matrix, bundles)
    recovery = mining_outputs["bundle_recovery"]
    logger.info(
        "Mined rules -> Global: %d | Peak: %d | Off-Peak: %d | Bundle Recovery: %d/%d (%.0f%%).",
        len(mining_outputs["rules_global"]),
        len(mining_outputs["rules_peak"]),
        len(mining_outputs["rules_offpeak"]),
        recovery["recovered_count"],
        recovery["total_bundles"],
        recovery["recovery_rate"] * 100.0,
    )

    # Step 4: Fit full similarity matrix & export Business Rules table
    logger.info("Step 4/6: Computing item similarity matrix and exporting business rules table...")
    pop_full = PopularityRecommender(catalogue).fit(basket_matrix)
    sim_full = ItemSimilarityRecommender(catalogue, popularity_fallback=pop_full).fit(basket_matrix)
    sim_full.save_similarity_matrix()
    br_table = export_business_rules_table()
    logger.info("Saved similarity matrix %s and %d business rules.", sim_full.similarity_df.shape, len(br_table))

    # Step 5: Chronological 80/20 offline evaluation
    logger.info("Step 5/6: Running chronological 80/20 offline evaluation (k = 1, 3, 5)...")
    eval_df = run_offline_evaluation(transactions, catalogue)
    logger.info("Offline evaluation complete:\n%s", eval_df.to_string(index=False))

    # Step 6: Public UCI Online Retail validation
    uci_status: dict[str, Any] = {"status": "skipped_by_flag"}
    if run_uci:
        logger.info("Step 6/6: Running UCI Online Retail validation...")
        uci_status = run_uci_validation()
        logger.info("UCI validation status: %s", uci_status.get("status"))
    else:
        logger.info("Step 6/6: Skipped UCI Online Retail validation (--skip-uci).")

    logger.info("%s pipeline finished cleanly.", BRAND_NAME)
    return {
        "catalogue_skus": len(catalogue),
        "baskets": int(transactions["basket_id"].nunique()),
        "mean_basket_size": round(mean_basket_size, 3),
        "rules_global": len(mining_outputs["rules_global"]),
        "rules_peak": len(mining_outputs["rules_peak"]),
        "rules_offpeak": len(mining_outputs["rules_offpeak"]),
        "bundle_recovery": recovery,
        "evaluation": eval_df,
        "uci_status": uci_status,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the end-to-end FolioLedger DS-505 Market Basket backend pipeline."
    )
    parser.add_argument(
        "--skip-uci",
        action="store_true",
        help="Skip the public UCI Online Retail download/cleaning validation step.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_pipeline(run_uci=not args.skip_uci)
"""Chronological 80/20 offline evaluation (Hit Rate, Precision, Coverage @ 1, 3, 5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.basket import build_basket_matrix
from src.config import EVALUATION_RESULTS_PATH, PEAK_MONTHS, SEED, ensure_directories
from src.mining import mine_rules_for_matrix
from src.recommenders import (
    AssociationRulesRecommender,
    ItemSimilarityRecommender,
    PopularityRecommender,
)


def compute_offline_metrics(
    predictions_by_basket: dict[str, list[str]],
    hidden_items: dict[str, str],
    catalog_size: int,
    ks: tuple[int, ...] = (1, 3, 5),
) -> dict[str, float | int]:
    """Compute Hit Rate@k, Precision@k, and Coverage@k for leave-one-out evaluation.

    Args:
        predictions_by_basket: Mapping of ``basket_id -> ordered predicted product names``.
        hidden_items: Mapping of ``basket_id -> held-out ground-truth product name``.
        catalog_size: Total number of SKUs in the product catalogue (60).
        ks: Cutoff ranks to evaluate.

    Returns:
        Dictionary of evaluation metrics rounded to 4 decimal places.
    """
    basket_ids = [bid for bid in hidden_items if bid in predictions_by_basket]
    n_baskets = len(basket_ids)
    metrics: dict[str, float | int] = {"test_baskets": n_baskets}

    for k in ks:
        hits = 0
        recommended_unique: set[str] = set()
        for bid in basket_ids:
            top_k_preds = predictions_by_basket[bid][:k]
            recommended_unique.update(top_k_preds)
            if hidden_items[bid] in top_k_preds:
                hits += 1
        hit_rate = hits / n_baskets if n_baskets > 0 else 0.0
        precision = hit_rate / float(k) if n_baskets > 0 else 0.0
        coverage = len(recommended_unique) / float(catalog_size) if catalog_size > 0 else 0.0

        metrics[f"hit_rate_at_{k}"] = round(hit_rate, 4)
        metrics[f"precision_at_{k}"] = round(precision, 4)
        metrics[f"coverage_at_{k}"] = round(coverage, 4)

    return metrics


def split_baskets_chronologically(
    transactions_df: pd.DataFrame,
    train_ratio: float = 0.80,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split transactions chronologically into earliest 80% train and latest 20% test baskets."""
    basket_meta = (
        transactions_df.groupby("basket_id", as_index=False)
        .agg(
            timestamp=("timestamp", "min"),
            month=("month", "first"),
        )
        .sort_values(by=["timestamp", "basket_id"])
        .reset_index(drop=True)
    )
    split_idx = int(len(basket_meta) * train_ratio)
    train_ids = set(basket_meta.iloc[:split_idx]["basket_id"])
    test_meta = basket_meta.iloc[split_idx:].reset_index(drop=True)
    test_ids = set(test_meta["basket_id"])

    train_txns = transactions_df.loc[transactions_df["basket_id"].isin(train_ids)].copy()
    test_txns = transactions_df.loc[transactions_df["basket_id"].isin(test_ids)].copy()
    return train_txns, test_txns, test_meta


def run_offline_evaluation(
    transactions_df: pd.DataFrame,
    catalogue_df: pd.DataFrame,
    train_ratio: float = 0.80,
    seed: int = SEED,
    output_path: Path = EVALUATION_RESULTS_PATH,
) -> pd.DataFrame:
    """Fit all 4 models strictly on earliest 80% baskets and evaluate on latest 20%."""
    ensure_directories()

    train_txns, test_txns, test_meta = split_baskets_chronologically(
        transactions_df,
        train_ratio=train_ratio,
    )

    # Fit ALL training artifacts strictly on train_txns (zero data leakage)
    train_matrix = build_basket_matrix(train_txns)
    train_peak_matrix = build_basket_matrix(
        train_txns.loc[train_txns["month"].isin(PEAK_MONTHS)]
    )
    train_offpeak_matrix = build_basket_matrix(
        train_txns.loc[~train_txns["month"].isin(PEAK_MONTHS)]
    )

    rules_global = mine_rules_for_matrix(
        train_matrix, season_scope="Global", min_support=0.01, min_lift=1.0
    )
    rules_peak = mine_rules_for_matrix(
        train_peak_matrix, season_scope="Peak", min_support=0.01, min_lift=1.0
    )
    rules_offpeak = mine_rules_for_matrix(
        train_offpeak_matrix, season_scope="Off-Peak", min_support=0.01, min_lift=1.0
    )

    pop_model = PopularityRecommender(catalogue_df).fit(train_matrix)
    sim_model = ItemSimilarityRecommender(
        catalogue_df, popularity_fallback=pop_model
    ).fit(train_matrix)

    global_rules_model = AssociationRulesRecommender(
        catalogue_df=catalogue_df,
        rules_global=rules_global,
        mode="global",
        similarity_fallback=sim_model,
        popularity_fallback=pop_model,
    )
    season_rules_model = AssociationRulesRecommender(
        catalogue_df=catalogue_df,
        rules_global=rules_global,
        rules_peak=rules_peak,
        rules_offpeak=rules_offpeak,
        mode="season_aware",
        similarity_fallback=sim_model,
        popularity_fallback=pop_model,
    )

    models: dict[str, Any] = {
        "Season-Aware Rules": season_rules_model,
        "Global Rules": global_rules_model,
        "Cosine Similarity": sim_model,
        "Popularity": pop_model,
    }

    # Prepare leave-one-out test baskets (>= 2 unique items)
    rng = np.random.default_rng(seed)
    basket_month_map = dict(zip(test_meta["basket_id"], test_meta["month"].astype(int)))
    grouped_test = (
        test_txns.groupby("basket_id")["product_name"]
        .apply(lambda s: sorted(set(s.astype(str))))
        .to_dict()
    )

    eval_cases: list[tuple[str, int, list[str], str]] = []
    hidden_items: dict[str, str] = {}
    for bid in test_meta["basket_id"]:
        items = grouped_test.get(bid, [])
        if len(items) < 2:
            continue
        hide_idx = int(rng.integers(0, len(items)))
        hidden = items[hide_idx]
        observed = [item for i, item in enumerate(items) if i != hide_idx]
        eval_cases.append((bid, basket_month_map[bid], observed, hidden))
        hidden_items[bid] = hidden

    catalog_size = len(catalogue_df)
    rows: list[dict[str, Any]] = []
    for model_name, model in models.items():
        predictions: dict[str, list[str]] = {}
        for bid, month, observed_items, _ in eval_cases:
            recs, _ = model.recommend(
                basket_items=observed_items,
                top_k=5,
                month=month,
                apply_business_rules=True,
            )
            predictions[bid] = [r["product_name"] for r in recs]

        metrics = compute_offline_metrics(
            predictions_by_basket=predictions,
            hidden_items=hidden_items,
            catalog_size=catalog_size,
            ks=(1, 3, 5),
        )
        rows.append({"model": model_name, **metrics})

    results_df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_path, index=False)
    return results_df
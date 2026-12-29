"""Modular recommendation models and 6-rule Business Rules Engine for FolioLedger."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from src.config import (
    BUSINESS_RULES_TABLE_PATH,
    MAX_RECOMMENDATIONS,
    MAX_SAME_CATEGORY,
    MIN_RULE_CONFIDENCE,
    MIN_RULE_LIFT,
    PEAK_MONTHS,
    SIMILARITY_MATRIX_PATH,
    ensure_directories,
)

BUSINESS_RULES_SPEC: list[dict[str, str]] = [
    {
        "rule_id": "BR-01",
        "rule_name": "Rule Quality Gate",
        "condition": f"Mined rule lift < {MIN_RULE_LIFT:.1f} or confidence < {MIN_RULE_CONFIDENCE:.2f}",
        "action": "Discard weak association rules before candidate ranking.",
        "business_reason": "Prevents noisy or coincidental cross-sell suggestions from eroding shopper trust.",
    },
    {
        "rule_id": "BR-02",
        "rule_name": "No Basket Duplicates",
        "condition": "Candidate item is already present in the customer's active basket.",
        "action": "Remove item from recommendation candidates.",
        "business_reason": "Avoids redundant prompts for stationery or books already selected.",
    },
    {
        "rule_id": "BR-03",
        "rule_name": "Top-5 Display Cap",
        "condition": f"Candidate list length exceeds {MAX_RECOMMENDATIONS} (or requested top_k).",
        "action": f"Truncate final shelf output to at most {MAX_RECOMMENDATIONS} items.",
        "business_reason": "Keeps checkout and product-page widgets scannable and reduces choice overload.",
    },
    {
        "rule_id": "BR-04",
        "rule_name": "Seasonal Relevance Filter",
        "condition": "Active month is Off-Peak (not in Mar, Apr, Aug, Sep) and item is Peak-Only Back-to-School.",
        "action": "Suppress Peak-Only Back-to-School items and bundles during Off-Peak months.",
        "business_reason": "Aligns merchandising with academic calendar demand instead of promoting admission packs off-season.",
    },
    {
        "rule_id": "BR-05",
        "rule_name": "Category Diversity Cap",
        "condition": f"More than {MAX_SAME_CATEGORY} recommended items share the same category.",
        "action": f"Cap each category at {MAX_SAME_CATEGORY} items unless fewer than top_k diverse candidates exist.",
        "business_reason": "Encourages cross-department basket expansion (e.g., pairing notebooks with pens and organizers).",
    },
    {
        "rule_id": "BR-06",
        "rule_name": "Cold-Start Fallback",
        "condition": "Fewer than top_k recommendations remain after primary model scoring and filtering.",
        "action": "Backfill remaining slots using Cosine Similarity first, then Popularity Baseline (is_fallback=True).",
        "business_reason": "Guarantees helpful recommendations even for rare SKUs, single-item carts, or new shoppers.",
    },
]


def export_business_rules_table(output_path: Path = BUSINESS_RULES_TABLE_PATH) -> pd.DataFrame:
    """Export the 6 business rules documentation table to CSV."""
    ensure_directories()
    df = pd.DataFrame(BUSINESS_RULES_SPEC)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


@dataclass(frozen=True)
class _ParsedRule:
    """Lightweight pre-parsed association rule for fast subset matching."""

    antecedents: frozenset[str]
    consequents: tuple[str, ...]
    support: float
    confidence: float
    lift: float
    plain_insight: str


def _parse_item_list(raw_val: Any) -> list[str]:
    """Parse a JSON list string, Python sequence, or comma-separated string."""
    if isinstance(raw_val, (list, tuple, set, frozenset)):
        return [str(x) for x in raw_val]
    if isinstance(raw_val, str):
        text = raw_val.strip()
        if text.startswith("["):
            return [str(x) for x in json.loads(text)]
        return [part.strip() for part in text.split(",") if part.strip()]
    return []


def _parse_rules_df(rules_df: pd.DataFrame | None) -> list[_ParsedRule]:
    """Convert a rules DataFrame into fast in-memory ``_ParsedRule`` records."""
    if rules_df is None or rules_df.empty:
        return []
    parsed: list[_ParsedRule] = []
    ant_col = "antecedents_list" if "antecedents_list" in rules_df.columns else "antecedents_str"
    cons_col = "consequents_list" if "consequents_list" in rules_df.columns else "consequents_str"
    has_insight = "plain_insight" in rules_df.columns

    for row in rules_df.itertuples(index=False):
        ant_items = _parse_item_list(getattr(row, ant_col))
        cons_items = _parse_item_list(getattr(row, cons_col))
        if not ant_items or not cons_items:
            continue
        insight = (
            str(getattr(row, "plain_insight"))
            if has_insight
            else f"Frequently bought with {', '.join(ant_items)}."
        )
        parsed.append(
            _ParsedRule(
                antecedents=frozenset(ant_items),
                consequents=tuple(cons_items),
                support=float(getattr(row, "support")),
                confidence=float(getattr(row, "confidence")),
                lift=float(getattr(row, "lift")),
                plain_insight=insight,
            )
        )
    return parsed


def _catalogue_lookup(catalogue_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Build a fast product_name -> metadata dictionary."""
    return {
        str(row["product_name"]): {
            "product_id": str(row["product_id"]),
            "product_name": str(row["product_name"]),
            "category": str(row["category"]),
            "price": round(float(row["price"]), 2),
            "is_seasonal_bts": bool(row["is_seasonal_bts"]),
        }
        for _, row in catalogue_df.iterrows()
    }


def _make_recommendation_dict(
    meta: dict[str, Any],
    score: float,
    method: str,
    plain_insight: str,
    lift: float | None = None,
    confidence: float | None = None,
    support: float | None = None,
    similarity: float | None = None,
    is_fallback: bool = False,
    rank: int = 0,
) -> dict[str, Any]:
    """Construct a recommendation dictionary adhering strictly to the FolioLedger contract."""
    return {
        "rank": rank,
        "product_id": meta["product_id"],
        "product_name": meta["product_name"],
        "category": meta["category"],
        "price": meta["price"],
        "score": round(float(score), 6),
        "method": method,
        "lift": round(float(lift), 4) if lift is not None else None,
        "confidence": round(float(confidence), 4) if confidence is not None else None,
        "support": round(float(support), 4) if support is not None else None,
        "similarity": round(float(similarity), 4) if similarity is not None else None,
        "is_fallback": bool(is_fallback),
        "plain_insight": plain_insight,
    }


class BusinessRulesEngine:
    """Applies and audits the 6 explicit FolioLedger merchandising business rules."""

    def __init__(
        self,
        catalogue_df: pd.DataFrame,
        min_lift: float = MIN_RULE_LIFT,
        min_confidence: float = MIN_RULE_CONFIDENCE,
        max_recommendations: int = MAX_RECOMMENDATIONS,
        max_same_category: int = MAX_SAME_CATEGORY,
        peak_months: list[int] | None = None,
    ) -> None:
        self.catalogue = catalogue_df.copy()
        self.meta_by_name = _catalogue_lookup(catalogue_df)
        self.min_lift = min_lift
        self.min_confidence = min_confidence
        self.max_recommendations = max_recommendations
        self.max_same_category = max_same_category
        self.peak_months = set(peak_months if peak_months is not None else PEAK_MONTHS)
        self.seasonal_bts_items: set[str] = {
            name for name, meta in self.meta_by_name.items() if meta["is_seasonal_bts"]
        }

    def export_rules_table(self, output_path: Path = BUSINESS_RULES_TABLE_PATH) -> pd.DataFrame:
        """Export the 6 business rules table to CSV."""
        return export_business_rules_table(output_path)

    def apply(
        self,
        candidates: list[dict[str, Any]],
        basket_items: list[str],
        top_k: int = MAX_RECOMMENDATIONS,
        month: int | None = None,
        similarity_fallback: ItemSimilarityRecommender | None = None,
        popularity_fallback: PopularityRecommender | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Apply BR-01 through BR-06 to candidate recommendations and return audit log."""
        audit: list[dict[str, Any]] = []
        basket_set = set(basket_items)
        effective_cap = min(max(int(top_k), 1), self.max_recommendations)
        is_offpeak = month is not None and int(month) not in self.peak_months

        # BR-01: Rule Quality Gate (applies to association-rule candidates)
        br01_kept: list[dict[str, Any]] = []
        br01_dropped = 0
        for cand in candidates:
            is_rule_cand = cand.get("lift") is not None or cand.get("confidence") is not None
            if is_rule_cand:
                lift_val = cand.get("lift") or 0.0
                conf_val = cand.get("confidence") or 0.0
                if lift_val < self.min_lift or conf_val < self.min_confidence:
                    br01_dropped += 1
                    continue
            br01_kept.append(dict(cand))
        audit.append(
            {
                "rule_id": "BR-01",
                "rule_name": "Rule Quality Gate",
                "applied": br01_dropped > 0,
                "items_affected": br01_dropped,
                "detail": (
                    f"Filtered {br01_dropped} weak rule candidate(s) below "
                    f"lift >= {self.min_lift} and confidence >= {self.min_confidence}."
                ),
            }
        )

        # BR-02: No Basket Duplicates (also deduplicate candidate list by product_name)
        br02_kept: list[dict[str, Any]] = []
        seen_names: set[str] = set()
        br02_dropped = 0
        for cand in br01_kept:
            name = cand["product_name"]
            if name in basket_set or name in seen_names:
                br02_dropped += 1
                continue
            seen_names.add(name)
            br02_kept.append(cand)
        audit.append(
            {
                "rule_id": "BR-02",
                "rule_name": "No Basket Duplicates",
                "applied": br02_dropped > 0,
                "items_affected": br02_dropped,
                "detail": f"Removed {br02_dropped} basket duplicate or repeated candidate(s).",
            }
        )

        # BR-04: Seasonal Relevance Filter (suppress Peak-Only BTS items in Off-Peak)
        br04_kept: list[dict[str, Any]] = []
        br04_dropped = 0
        for cand in br02_kept:
            if is_offpeak and cand["product_name"] in self.seasonal_bts_items:
                br04_dropped += 1
                continue
            br04_kept.append(cand)
        audit.append(
            {
                "rule_id": "BR-04",
                "rule_name": "Seasonal Relevance Filter",
                "applied": is_offpeak and br04_dropped > 0,
                "items_affected": br04_dropped,
                "detail": (
                    f"Off-Peak month {month}: suppressed {br04_dropped} Peak-Only BTS item(s)."
                    if is_offpeak
                    else "Peak month or unspecified month: seasonal suppression inactive."
                ),
            }
        )

        # BR-05: Category Diversity Cap (max 2 per category unless fewer than cap candidates)
        selected: list[dict[str, Any]] = []
        overflow: list[dict[str, Any]] = []
        cat_counts: dict[str, int] = {}
        br05_deferred = 0

        for cand in br04_kept:
            cat = cand["category"]
            if cat_counts.get(cat, 0) < self.max_same_category:
                selected.append(cand)
                cat_counts[cat] = cat_counts.get(cat, 0) + 1
            else:
                overflow.append(cand)
                br05_deferred += 1

        # BR-06: Cold-Start Fallback (Cosine Similarity first, then Popularity)
        fallback_added = 0
        selected_names = {c["product_name"] for c in selected}
        if len(selected) < effective_cap:
            fallback_sources: list[tuple[str, Any]] = []
            if similarity_fallback is not None:
                fallback_sources.append(("similarity", similarity_fallback))
            if popularity_fallback is not None:
                fallback_sources.append(("popularity", popularity_fallback))

            for _, fb_model in fallback_sources:
                if len(selected) >= effective_cap:
                    break
                fb_cands, _ = fb_model.recommend(
                    basket_items=list(basket_set),
                    top_k=len(self.meta_by_name),
                    month=month,
                    apply_business_rules=False,
                )
                for cand in fb_cands:
                    if len(selected) >= effective_cap:
                        break
                    name = cand["product_name"]
                    if name in basket_set or name in selected_names:
                        continue
                    if is_offpeak and name in self.seasonal_bts_items:
                        continue
                    cat = cand["category"]
                    if cat_counts.get(cat, 0) >= self.max_same_category:
                        continue
                    fb_item = dict(cand)
                    fb_item["is_fallback"] = True
                    selected.append(fb_item)
                    selected_names.add(name)
                    cat_counts[cat] = cat_counts.get(cat, 0) + 1
                    fallback_added += 1

        # If still short of effective_cap (e.g., no fallbacks supplied), release BR-05 overflow
        if len(selected) < effective_cap and overflow:
            for cand in overflow:
                if len(selected) >= effective_cap:
                    break
                if cand["product_name"] not in selected_names:
                    selected.append(cand)
                    selected_names.add(cand["product_name"])

        audit.append(
            {
                "rule_id": "BR-05",
                "rule_name": "Category Diversity Cap",
                "applied": br05_deferred > 0,
                "items_affected": br05_deferred,
                "detail": (
                    f"Deferred {br05_deferred} same-category candidate(s) exceeding "
                    f"max {self.max_same_category} per category."
                ),
            }
        )
        audit.append(
            {
                "rule_id": "BR-06",
                "rule_name": "Cold-Start Fallback",
                "applied": fallback_added > 0,
                "items_affected": fallback_added,
                "detail": f"Backfilled {fallback_added} slot(s) via Similarity/Popularity fallback.",
            }
        )

        # BR-03: Top-5 Display Cap
        before_cap = len(selected)
        final_recs = selected[:effective_cap]
        br03_truncated = max(0, before_cap - len(final_recs))
        audit.append(
            {
                "rule_id": "BR-03",
                "rule_name": "Top-5 Display Cap",
                "applied": br03_truncated > 0 or int(top_k) > self.max_recommendations,
                "items_affected": br03_truncated,
                "detail": f"Capped display output at {len(final_recs)} recommendation(s) (max {self.max_recommendations}).",
            }
        )

        for rank_idx, rec in enumerate(final_recs, start=1):
            rec["rank"] = rank_idx

        return final_recs, audit


class PopularityRecommender:
    """Baseline recommender ranking SKUs by training basket frequency."""

    def __init__(self, catalogue_df: pd.DataFrame) -> None:
        self.catalogue = catalogue_df.copy()
        self.meta_by_name = _catalogue_lookup(catalogue_df)
        self.business_rules = BusinessRulesEngine(catalogue_df)
        self.ranked_items: list[tuple[str, float]] = []

    def fit(self, basket_matrix: pd.DataFrame) -> PopularityRecommender:
        """Fit basket frequency scores on a training basket matrix."""
        if basket_matrix.empty:
            self.ranked_items = [(name, 0.0) for name in sorted(self.meta_by_name)]
            return self
        freqs = basket_matrix.astype(bool).mean(axis=0)
        scored: list[tuple[str, float]] = []
        for name in self.meta_by_name:
            scored.append((name, float(freqs.get(name, 0.0))))
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        self.ranked_items = scored
        return self

    def recommend(
        self,
        basket_items: list[str],
        top_k: int = MAX_RECOMMENDATIONS,
        month: int | None = None,
        apply_business_rules: bool = True,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Return popularity-ranked recommendations with optional business rules."""
        basket_set = set(basket_items)
        candidates: list[dict[str, Any]] = []
        for name, freq in self.ranked_items:
            if name in basket_set or name not in self.meta_by_name:
                continue
            meta = self.meta_by_name[name]
            insight = (
                f"Popular storewide bestseller appearing in {freq * 100:.1f}% "
                f"of training baskets."
            )
            candidates.append(
                _make_recommendation_dict(
                    meta=meta,
                    score=freq,
                    method="Popularity",
                    plain_insight=insight,
                    support=freq,
                    is_fallback=False,
                )
            )

        if apply_business_rules:
            return self.business_rules.apply(
                candidates=candidates,
                basket_items=basket_items,
                top_k=top_k,
                month=month,
            )

        limited = candidates[: max(int(top_k), 0)]
        for idx, rec in enumerate(limited, start=1):
            rec["rank"] = idx
        return limited, []


class ItemSimilarityRecommender:
    """Item-to-item cosine similarity recommender built on the basket matrix."""

    def __init__(
        self,
        catalogue_df: pd.DataFrame,
        popularity_fallback: PopularityRecommender | None = None,
    ) -> None:
        self.catalogue = catalogue_df.copy()
        self.meta_by_name = _catalogue_lookup(catalogue_df)
        self.business_rules = BusinessRulesEngine(catalogue_df)
        self.popularity_fallback = popularity_fallback
        self.item_names: list[str] = []
        self.item_to_idx: dict[str, int] = {}
        self.similarity_array: np.ndarray = np.empty((0, 0), dtype=float)
        self.similarity_df: pd.DataFrame = pd.DataFrame()

    def fit(self, basket_matrix: pd.DataFrame) -> ItemSimilarityRecommender:
        """Compute item-to-item cosine similarity on the transposed training matrix."""
        if basket_matrix.empty:
            self.item_names = []
            self.item_to_idx = {}
            self.similarity_array = np.empty((0, 0), dtype=float)
            self.similarity_df = pd.DataFrame()
            return self

        bool_matrix = basket_matrix.astype(float)
        self.item_names = [str(c) for c in bool_matrix.columns]
        self.item_to_idx = {name: i for i, name in enumerate(self.item_names)}

        sim = cosine_similarity(bool_matrix.to_numpy().T)
        np.fill_diagonal(sim, 0.0)
        self.similarity_array = sim
        self.similarity_df = pd.DataFrame(
            sim,
            index=self.item_names,
            columns=self.item_names,
        )
        return self

    def load_similarity_matrix(self, sim_df: pd.DataFrame) -> ItemSimilarityRecommender:
        """Load a precomputed item-to-item similarity DataFrame."""
        self.item_names = [str(c) for c in sim_df.columns]
        self.item_to_idx = {name: i for i, name in enumerate(self.item_names)}
        arr = sim_df.to_numpy(dtype=float, copy=True)
        np.fill_diagonal(arr, 0.0)
        self.similarity_array = arr
        self.similarity_df = pd.DataFrame(arr, index=self.item_names, columns=self.item_names)
        return self

    def save_similarity_matrix(self, output_path: Path = SIMILARITY_MATRIX_PATH) -> Path:
        """Persist the item-to-item cosine similarity DataFrame to Parquet."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.similarity_df.to_parquet(output_path, engine="pyarrow")
        return output_path

    def recommend(
        self,
        basket_items: list[str],
        top_k: int = MAX_RECOMMENDATIONS,
        month: int | None = None,
        apply_business_rules: bool = True,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Score candidate items by summed cosine similarity to active basket items."""
        basket_set = set(basket_items)
        valid_indices = [self.item_to_idx[item] for item in basket_set if item in self.item_to_idx]

        candidates: list[dict[str, Any]] = []
        if valid_indices and self.similarity_array.size > 0:
            scores = self.similarity_array[valid_indices].sum(axis=0)
            order = np.argsort(-scores)
            for idx in order:
                score = float(scores[idx])
                if score <= 0.0:
                    break
                name = self.item_names[int(idx)]
                if name in basket_set or name not in self.meta_by_name:
                    continue
                # Find strongest matching anchor item in basket for clear explanation
                best_anchor_idx = max(
                    valid_indices,
                    key=lambda bi: float(self.similarity_array[bi, int(idx)]),
                )
                best_anchor_name = self.item_names[best_anchor_idx]
                best_pair_sim = float(self.similarity_array[best_anchor_idx, int(idx)])
                insight = (
                    f"Strong co-purchase match with {best_anchor_name} "
                    f"(cosine similarity {best_pair_sim:.2f}, summed score {score:.2f})."
                )
                candidates.append(
                    _make_recommendation_dict(
                        meta=self.meta_by_name[name],
                        score=score,
                        method="Cosine Similarity",
                        plain_insight=insight,
                        similarity=score,
                        is_fallback=False,
                    )
                )

        if apply_business_rules:
            return self.business_rules.apply(
                candidates=candidates,
                basket_items=basket_items,
                top_k=top_k,
                month=month,
                similarity_fallback=None,
                popularity_fallback=self.popularity_fallback,
            )

        limited = candidates[: max(int(top_k), 0)]
        for idx, rec in enumerate(limited, start=1):
            rec["rank"] = idx
        return limited, []


class AssociationRulesRecommender:
    """Association rule recommender supporting Global and Season-Aware modes."""

    def __init__(
        self,
        catalogue_df: pd.DataFrame,
        rules_global: pd.DataFrame,
        rules_peak: pd.DataFrame | None = None,
        rules_offpeak: pd.DataFrame | None = None,
        mode: str = "season_aware",
        similarity_fallback: ItemSimilarityRecommender | None = None,
        popularity_fallback: PopularityRecommender | None = None,
    ) -> None:
        if mode not in ("global", "season_aware"):
            raise ValueError(f"Unsupported mode '{mode}'. Expected 'global' or 'season_aware'.")
        self.catalogue = catalogue_df.copy()
        self.meta_by_name = _catalogue_lookup(catalogue_df)
        self.mode = mode
        self.business_rules = BusinessRulesEngine(catalogue_df)
        self.similarity_fallback = similarity_fallback
        self.popularity_fallback = popularity_fallback

        self.parsed_global = _parse_rules_df(rules_global)
        self.parsed_peak = _parse_rules_df(rules_peak)
        self.parsed_offpeak = _parse_rules_df(rules_offpeak)

    def _select_rule_pool(self, month: int | None) -> tuple[list[_ParsedRule], str]:
        """Select active rule set according to mode and month."""
        if self.mode == "season_aware" and month is not None:
            if int(month) in PEAK_MONTHS and self.parsed_peak:
                return self.parsed_peak, "Season-Aware Rules (Peak)"
            if int(month) not in PEAK_MONTHS and self.parsed_offpeak:
                return self.parsed_offpeak, "Season-Aware Rules (Off-Peak)"
        return self.parsed_global, (
            "Season-Aware Rules (Global)" if self.mode == "season_aware" else "Global Rules"
        )

    def recommend(
        self,
        basket_items: list[str],
        top_k: int = MAX_RECOMMENDATIONS,
        month: int | None = None,
        apply_business_rules: bool = True,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Match basket subsets against rule antecedents and rank candidate consequents."""
        basket_set = set(basket_items)
        rule_pool, method_label = self._select_rule_pool(month)

        best_by_item: dict[str, tuple[float, float, float, _ParsedRule]] = {}
        if basket_set:
            for rule in rule_pool:
                if not rule.antecedents.issubset(basket_set):
                    continue
                for cons_item in rule.consequents:
                    if cons_item in basket_set or cons_item not in self.meta_by_name:
                        continue
                    # When business rules are enabled, gate weak rules before selecting
                    # the best supporting rule per item so strong rules are not masked.
                    if apply_business_rules and (
                        rule.lift < self.business_rules.min_lift
                        or rule.confidence < self.business_rules.min_confidence
                    ):
                        continue
                    score_key = (rule.confidence, rule.lift, rule.support)
                    prev = best_by_item.get(cons_item)
                    if prev is None or score_key > (prev[0], prev[1], prev[2]):
                        best_by_item[cons_item] = (
                            rule.confidence,
                            rule.lift,
                            rule.support,
                            rule,
                        )

        ranked = sorted(
            best_by_item.items(),
            key=lambda kv: (kv[1][0], kv[1][1], kv[1][2]),
            reverse=True,
        )

        candidates: list[dict[str, Any]] = []
        for item_name, (conf, lift, sup, rule) in ranked:
            composite_score = conf * lift
            candidates.append(
                _make_recommendation_dict(
                    meta=self.meta_by_name[item_name],
                    score=composite_score,
                    method=method_label,
                    plain_insight=rule.plain_insight,
                    lift=lift,
                    confidence=conf,
                    support=sup,
                    similarity=None,
                    is_fallback=False,
                )
            )

        if apply_business_rules:
            return self.business_rules.apply(
                candidates=candidates,
                basket_items=basket_items,
                top_k=top_k,
                month=month,
                similarity_fallback=self.similarity_fallback,
                popularity_fallback=self.popularity_fallback,
            )

        limited = candidates[: max(int(top_k), 0)]
        for idx, rec in enumerate(limited, start=1):
            rec["rank"] = idx
        return limited, []
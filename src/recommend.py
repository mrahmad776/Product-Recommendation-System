"""Executable CLI for querying FolioLedger product recommendations."""

from __future__ import annotations

import argparse
import sys
from typing import Any

import pandas as pd

from src.config import (
    BASKET_MATRIX_PATH,
    BRAND_NAME,
    CATALOGUE_PATH,
    PEAK_MONTHS,
    RULES_GLOBAL_PATH,
    RULES_OFFPEAK_PATH,
    RULES_PEAK_PATH,
    SIMILARITY_MATRIX_PATH,
)
from src.recommenders import (
    AssociationRulesRecommender,
    ItemSimilarityRecommender,
    PopularityRecommender,
)


def _resolve_input_items(
    raw_items: list[str],
    catalogue_df: pd.DataFrame,
) -> tuple[list[str], list[str]]:
    """Resolve user-supplied SKU codes or product names into canonical product names."""
    name_by_lower = {
        str(name).lower(): str(name) for name in catalogue_df["product_name"]
    }
    name_by_sku = {
        str(row["product_id"]).upper(): str(row["product_name"])
        for _, row in catalogue_df.iterrows()
    }

    flattened: list[str] = []
    for entry in raw_items:
        for token in entry.split(","):
            cleaned = token.strip()
            if cleaned:
                flattened.append(cleaned)

    resolved: list[str] = []
    unknown: list[str] = []
    for token in flattened:
        if token.upper() in name_by_sku:
            resolved.append(name_by_sku[token.upper()])
        elif token.lower() in name_by_lower:
            resolved.append(name_by_lower[token.lower()])
        else:
            unknown.append(token)
    return list(dict.fromkeys(resolved)), unknown


def _format_evidence(rec: dict[str, Any]) -> str:
    """Format model evidence badge for crisp terminal display."""
    if rec["lift"] is not None and rec["confidence"] is not None and rec["support"] is not None:
        return (
            f"LIFT {rec['lift']:.2f} | CONF {rec['confidence'] * 100:.0f}% | "
            f"SUPP {rec['support'] * 100:.1f}%"
        )
    if rec["similarity"] is not None:
        prefix = "FALLBACK COSINE" if rec["is_fallback"] else "COSINE"
        return f"{prefix} {rec['similarity']:.2f}"
    prefix = "FALLBACK POPULARITY" if rec["is_fallback"] else "POPULARITY"
    supp = rec["support"] if rec["support"] is not None else rec["score"]
    return f"{prefix} {supp * 100:.1f}%"


def _render_terminal_table(recommendations: list[dict[str, Any]]) -> str:
    """Render recommendations in a clean ASCII box table."""
    if not recommendations:
        return "No recommendations met the active criteria."

    headers = ["Rank", "SKU", "Product", "Category", "Price", "Evidence", "Plain-Language Insight"]
    rows: list[list[str]] = []
    for rec in recommendations:
        rows.append(
            [
                str(rec["rank"]),
                rec["product_id"],
                rec["product_name"],
                rec["category"],
                f"${rec['price']:.2f}",
                _format_evidence(rec),
                rec["plain_insight"],
            ]
        )

    widths = [
        max(len(headers[col]), max(len(r[col]) for r in rows))
        for col in range(len(headers))
    ]
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    header_line = "| " + " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))) + " |"
    data_lines = [
        "| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) + " |"
        for row in rows
    ]
    return "\n".join([sep, header_line, sep, *data_lines, sep])


def _load_models() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load precomputed pipeline artifacts and instantiate all 4 recommenders."""
    required = [
        CATALOGUE_PATH,
        BASKET_MATRIX_PATH,
        RULES_GLOBAL_PATH,
        RULES_PEAK_PATH,
        RULES_OFFPEAK_PATH,
        SIMILARITY_MATRIX_PATH,
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required artifacts:\n  - "
            + "\n  - ".join(missing)
            + "\nRun `python -m src.pipeline` first."
        )

    catalogue_df = pd.read_csv(CATALOGUE_PATH)
    basket_matrix = pd.read_parquet(BASKET_MATRIX_PATH)
    rules_global = pd.read_csv(RULES_GLOBAL_PATH)
    rules_peak = pd.read_csv(RULES_PEAK_PATH)
    rules_offpeak = pd.read_csv(RULES_OFFPEAK_PATH)
    sim_df = pd.read_parquet(SIMILARITY_MATRIX_PATH)

    pop_model = PopularityRecommender(catalogue_df).fit(basket_matrix)
    sim_model = ItemSimilarityRecommender(
        catalogue_df, popularity_fallback=pop_model
    ).load_similarity_matrix(sim_df)

    models: dict[str, Any] = {
        "season_aware": AssociationRulesRecommender(
            catalogue_df=catalogue_df,
            rules_global=rules_global,
            rules_peak=rules_peak,
            rules_offpeak=rules_offpeak,
            mode="season_aware",
            similarity_fallback=sim_model,
            popularity_fallback=pop_model,
        ),
        "global": AssociationRulesRecommender(
            catalogue_df=catalogue_df,
            rules_global=rules_global,
            mode="global",
            similarity_fallback=sim_model,
            popularity_fallback=pop_model,
        ),
        "similarity": sim_model,
        "popularity": pop_model,
    }
    return catalogue_df, models


def build_parser() -> argparse.ArgumentParser:
    """Create the argparse CLI parser for src.recommend."""
    parser = argparse.ArgumentParser(
        description=f"{BRAND_NAME} Market Basket Recommendation CLI",
    )
    parser.add_argument(
        "--items",
        nargs="+",
        required=True,
        help="Active basket product names or SKU IDs (space-separated or comma-separated).",
    )
    parser.add_argument(
        "--month",
        type=int,
        default=None,
        choices=range(1, 13),
        metavar="1-12",
        help="Active calendar month (1-12) for season-aware rules and BR-04 filtering.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="season_aware",
        choices=["season_aware", "global", "similarity", "popularity"],
        help="Recommendation model to query (default: season_aware).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of recommendations to display (capped at 5 when business rules enabled).",
    )
    parser.add_argument(
        "--no-business-rules",
        action="store_true",
        help="Disable the 6-rule Business Rules Engine and return raw model output.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        catalogue_df, models = _load_models()
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    resolved_items, unknown_items = _resolve_input_items(args.items, catalogue_df)
    if unknown_items:
        print(f"WARNING: Unrecognized item(s) ignored: {', '.join(unknown_items)}")
    if not resolved_items:
        print("ERROR: No valid catalogue items supplied.", file=sys.stderr)
        return 1

    season_label = (
        "Unspecified"
        if args.month is None
        else ("Peak (Back-to-School)" if args.month in PEAK_MONTHS else "Off-Peak")
    )
    apply_br = not args.no_business_rules
    model = models[args.model]
    recommendations, audit = model.recommend(
        basket_items=resolved_items,
        top_k=args.top_k,
        month=args.month,
        apply_business_rules=apply_br,
    )

    print(f"\n=== {BRAND_NAME} Recommendation Engine ===")
    print(f"Model         : {args.model}")
    print(f"Active Basket : {', '.join(resolved_items)}")
    print(f"Month / Season: {args.month if args.month else 'N/A'} ({season_label})")
    print(f"Business Rules: {'ENABLED (BR-01..BR-06)' if apply_br else 'DISABLED'}\n")
    print(_render_terminal_table(recommendations))

    if audit:
        print("\nBusiness Rules Audit:")
        for entry in audit:
            status = "TRIGGERED" if entry["applied"] else "PASSED"
            print(f"  [{entry['rule_id']} | {status}] {entry['rule_name']}: {entry['detail']}")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
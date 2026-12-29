"""8 automated pytest unit tests + test_verification_table.csv export for FolioLedger."""

from __future__ import annotations

from collections.abc import Iterator

import json
from typing import Any

import pandas as pd
import pytest
from mlxtend.frequent_patterns import fpgrowth

from src.basket import build_basket_matrix
from src.config import (
    MAX_RECOMMENDATIONS,
    MIN_RULE_CONFIDENCE,
    MIN_RULE_LIFT,
    PEAK_MONTHS,
    SEED,
    TEST_VERIFICATION_TABLE_PATH,
    ensure_directories,
)
from src.evaluation import compute_offline_metrics
from src.generator import (
    build_product_catalogue,
    generate_synthetic_transactions,
    get_planted_bundles,
)
from src.mining import mine_rules_for_matrix, safe_association_rules
from src.recommenders import (
    AssociationRulesRecommender,
    BusinessRulesEngine,
    ItemSimilarityRecommender,
    PopularityRecommender,
)


@pytest.fixture(scope="session", autouse=True)
def verification_log() -> Iterator[list[dict[str, str]]]:
    """Collect verification rows across all 8 tests and export CSV on session exit."""
    records: list[dict[str, str]] = []
    yield records
    ensure_directories()
    df = pd.DataFrame(
        records,
        columns=[
            "test_id",
            "test_name",
            "input_summary",
            "expected_result",
            "actual_result",
            "status",
        ],
    ).sort_values("test_id")
    df.to_csv(TEST_VERIFICATION_TABLE_PATH, index=False)


@pytest.fixture(scope="session")
def synthetic_dataset() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate a single deterministic synthetic dataset shared across tests."""
    catalogue = build_product_catalogue()
    transactions = generate_synthetic_transactions(catalogue=catalogue, seed=SEED)
    basket_matrix = build_basket_matrix(transactions)
    return catalogue, transactions, basket_matrix


def test_generator_reproducibility_and_constraints(
    synthetic_dataset: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    verification_log: list[dict[str, str]],
) -> None:
    """Test 1: Determinism plus DS-505 scale and schema constraints."""
    catalogue, txns_run1, _ = synthetic_dataset
    txns_run2 = generate_synthetic_transactions(catalogue=catalogue, seed=SEED)

    n_baskets = int(txns_run1["basket_id"].nunique())
    n_products = int(catalogue["product_id"].nunique())
    n_categories = int(catalogue["category"].nunique())
    n_customers = int(txns_run1["customer_id"].nunique())
    n_months = int(txns_run1["month"].nunique())
    identical = txns_run1.equals(txns_run2)

    assert identical is True
    assert n_baskets >= 5000
    assert n_products >= 50
    assert n_categories >= 5
    assert n_customers >= 200
    assert n_months >= 6
    assert catalogue.loc[catalogue["product_id"] == "SKU-029", "product_name"].iloc[0] == "Geometry Box"
    assert catalogue.loc[catalogue["product_id"] == "SKU-041", "product_name"].iloc[0] == "School Backpack"

    verification_log.append(
        {
            "test_id": "T-01",
            "test_name": "test_generator_reproducibility_and_constraints",
            "input_summary": "Two seeded runs (SEED=42), 6000 baskets, 60 SKUs",
            "expected_result": "100% identical outputs; >=5000 baskets, >=50 SKUs, >=5 cats, >=200 custs, >=6 months",
            "actual_result": (
                f"Identical={identical}; baskets={n_baskets}, SKUs={n_products}, "
                f"cats={n_categories}, custs={n_customers}, months={n_months}"
            ),
            "status": "PASS",
        }
    )


def test_peak_season_bundle_exclusivity(
    synthetic_dataset: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    verification_log: list[dict[str, str]],
) -> None:
    """Test 2: Peak-Only BTS bundles appear in peak months and are absent in off-peak."""
    _, txns, _ = synthetic_dataset
    peak_txns = txns.loc[txns["month"].isin(PEAK_MONTHS)]
    offpeak_txns = txns.loc[~txns["month"].isin(PEAK_MONTHS)]

    peak_baskets = peak_txns.groupby("basket_id")["product_name"].apply(set)
    offpeak_baskets = offpeak_txns.groupby("basket_id")["product_name"].apply(set)

    peak_only_bundles = [b for b in get_planted_bundles() if b["scope"] == "Peak Only"]
    peak_hits_summary: list[str] = []
    offpeak_hits_total = 0

    for bundle in peak_only_bundles:
        b_items = set(bundle["items"])
        peak_full_hits = int(peak_baskets.apply(lambda s: b_items.issubset(s)).sum())
        offpeak_full_hits = int(offpeak_baskets.apply(lambda s: b_items.issubset(s)).sum())
        assert peak_full_hits > 100
        assert offpeak_full_hits == 0
        peak_hits_summary.append(f"{bundle['bundle_id']}:{peak_full_hits}")
        offpeak_hits_total += offpeak_full_hits

    verification_log.append(
        {
            "test_id": "T-02",
            "test_name": "test_peak_season_bundle_exclusivity",
            "input_summary": "Peak months [3,4,8,9] vs Off-Peak months for BTS bundles 01 & 02",
            "expected_result": "Peak full-bundle baskets > 100 each; Off-Peak full-bundle baskets == 0",
            "actual_result": f"Peak hits ({', '.join(peak_hits_summary)}); Off-Peak hits={offpeak_hits_total}",
            "status": "PASS",
        }
    )


def test_basket_matrix_builder(verification_log: list[dict[str, str]]) -> None:
    """Test 3: Controlled 4-basket boolean matrix verification."""
    mini_txns = pd.DataFrame(
        [
            {"basket_id": "B1", "product_name": "Pen"},
            {"basket_id": "B1", "product_name": "Notebook"},
            {"basket_id": "B1", "product_name": "Pen"},  # duplicate line item
            {"basket_id": "B2", "product_name": "Pen"},
            {"basket_id": "B3", "product_name": "Notebook"},
            {"basket_id": "B3", "product_name": "Eraser"},
            {"basket_id": "B4", "product_name": "Eraser"},
        ]
    )
    matrix = build_basket_matrix(mini_txns)

    assert matrix.shape == (4, 3)
    assert all(dtype == bool for dtype in matrix.dtypes)
    assert bool(matrix.loc["B1", "Pen"]) is True
    assert bool(matrix.loc["B1", "Eraser"]) is False
    assert bool(matrix.loc["B2", "Notebook"]) is False
    assert bool(matrix.loc["B4", "Eraser"]) is True

    verification_log.append(
        {
            "test_id": "T-03",
            "test_name": "test_basket_matrix_builder",
            "input_summary": "4 controlled baskets across 3 items with duplicate line item",
            "expected_result": "Shape (4, 3), all bool dtypes, exact cell presence/absence",
            "actual_result": f"Shape={matrix.shape}, all_bool={all(d == bool for d in matrix.dtypes)}",
            "status": "PASS",
        }
    )


def test_hand_calculated_support_and_confidence(
    verification_log: list[dict[str, str]],
) -> None:
    """Test 4: Verify mlxtend output matches hand-calculated support 0.50 & confidence 0.6667."""
    # B1: {A, B}, B2: {A, B}, B3: {A, C}, B4: {C, D}
    # Support(A, B) = 2/4 = 0.50; Confidence(A -> B) = 2/3 = 0.6667
    toy_txns = pd.DataFrame(
        [
            {"basket_id": "B1", "product_name": "A"},
            {"basket_id": "B1", "product_name": "B"},
            {"basket_id": "B2", "product_name": "A"},
            {"basket_id": "B2", "product_name": "B"},
            {"basket_id": "B3", "product_name": "A"},
            {"basket_id": "B3", "product_name": "C"},
            {"basket_id": "B4", "product_name": "C"},
            {"basket_id": "B4", "product_name": "D"},
        ]
    )
    matrix = build_basket_matrix(toy_txns)
    freq = fpgrowth(matrix, min_support=0.25, use_colnames=True)
    rules = safe_association_rules(freq, metric="confidence", min_threshold=0.1)

    rule_a_to_b = rules.loc[
        (rules["antecedents"] == frozenset({"A"}))
        & (rules["consequents"] == frozenset({"B"}))
    ]
    assert len(rule_a_to_b) == 1
    actual_support = float(rule_a_to_b["support"].iloc[0])
    actual_conf = float(rule_a_to_b["confidence"].iloc[0])

    assert actual_support == pytest.approx(0.50, abs=1e-4)
    assert actual_conf == pytest.approx(0.6667, abs=1e-4)

    verification_log.append(
        {
            "test_id": "T-04",
            "test_name": "test_hand_calculated_support_and_confidence",
            "input_summary": "4-basket toy dataset: B1={A,B}, B2={A,B}, B3={A,C}, B4={C,D}",
            "expected_result": "Rule A -> B support=0.5000, confidence=0.6667",
            "actual_result": f"support={actual_support:.4f}, confidence={actual_conf:.4f}",
            "status": "PASS",
        }
    )


def test_recommendations_exclude_basket_items(
    synthetic_dataset: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    verification_log: list[dict[str, str]],
) -> None:
    """Test 5: No active basket item is ever returned by any recommender."""
    catalogue, _, basket_matrix = synthetic_dataset
    rules_global = mine_rules_for_matrix(basket_matrix, season_scope="Global", min_support=0.02)

    pop = PopularityRecommender(catalogue).fit(basket_matrix)
    sim = ItemSimilarityRecommender(catalogue, popularity_fallback=pop).fit(basket_matrix)
    assoc = AssociationRulesRecommender(
        catalogue_df=catalogue,
        rules_global=rules_global,
        mode="global",
        similarity_fallback=sim,
        popularity_fallback=pop,
    )

    basket = ["School Backpack", "Geometry Box", "A4 Sketchbook"]
    basket_set = set(basket)

    for model in (pop, sim, assoc):
        recs, _ = model.recommend(basket_items=basket, top_k=5, month=3, apply_business_rules=True)
        rec_names = {r["product_name"] for r in recs}
        assert rec_names.isdisjoint(basket_set)

    verification_log.append(
        {
            "test_id": "T-05",
            "test_name": "test_recommendations_exclude_basket_items",
            "input_summary": "Basket=['School Backpack', 'Geometry Box', 'A4 Sketchbook'] across 3 models",
            "expected_result": "Zero overlap between input basket and returned recommendations",
            "actual_result": "Disjoint verified across Popularity, Similarity, and AssociationRules",
            "status": "PASS",
        }
    )


def test_business_rules_enforcement(
    synthetic_dataset: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    verification_log: list[dict[str, str]],
) -> None:
    """Test 6: Verify BR-01 lift/conf gate, BR-03 max-5 cap, and BR-04 off-peak suppression."""
    catalogue, _, _ = synthetic_dataset
    engine = BusinessRulesEngine(catalogue)
    meta = {
        row["product_name"]: row for _, row in catalogue.iterrows()
    }

    def _cand(name: str, lift: float, conf: float) -> dict[str, Any]:
        row = meta[name]
        return {
            "rank": 0,
            "product_id": row["product_id"],
            "product_name": name,
            "category": row["category"],
            "price": float(row["price"]),
            "score": lift * conf,
            "method": "Test Rules",
            "lift": lift,
            "confidence": conf,
            "support": 0.05,
            "similarity": None,
            "is_fallback": False,
            "plain_insight": "Synthetic test candidate.",
        }

    candidates = [
        # Weak rule -> must fail BR-01
        _cand("Highlighter Set", lift=1.10, conf=0.20),
        # Peak-Only BTS items -> must fail BR-04 in Off-Peak month 6
        _cand("School Backpack", lift=3.20, conf=0.75),
        _cand("Geometry Box", lift=3.10, conf=0.72),
        # Strong year-round items across categories (>5 items to also test BR-03 cap)
        _cand("A4 Sketchbook", lift=4.50, conf=0.70),
        _cand("Acrylic Paint Set", lift=4.30, conf=0.68),
        _cand("Ruled Notebook 120p", lift=3.90, conf=0.74),
        _cand("Gel Pen Pack", lift=3.80, conf=0.71),
        _cand("Classic Fiction Novel", lift=4.10, conf=0.65),
        _cand("Magnetic Bookmark", lift=4.00, conf=0.64),
        _cand("Canvas Pencil Pouch", lift=2.90, conf=0.55),
    ]

    recs, audit = engine.apply(
        candidates=candidates,
        basket_items=["Paint Brush Pack"],
        top_k=8,  # exceeds MAX_RECOMMENDATIONS=5 to test BR-03
        month=6,  # Off-Peak month to test BR-04
    )
    rec_names = {r["product_name"] for r in recs}

    # BR-01: weak candidate excluded & all returned rule recs meet thresholds
    assert "Highlighter Set" not in rec_names
    assert all(r["lift"] >= MIN_RULE_LIFT and r["confidence"] >= MIN_RULE_CONFIDENCE for r in recs)
    # BR-03: capped at max 5
    assert len(recs) <= MAX_RECOMMENDATIONS
    # BR-04: Peak-Only BTS items suppressed in month 6
    assert "School Backpack" not in rec_names
    assert "Geometry Box" not in rec_names
    audit_ids = {a["rule_id"] for a in audit}
    assert {"BR-01", "BR-02", "BR-03", "BR-04", "BR-05", "BR-06"}.issubset(audit_ids)

    verification_log.append(
        {
            "test_id": "T-06",
            "test_name": "test_business_rules_enforcement",
            "input_summary": "10 synthetic candidates (weak, BTS, year-round), top_k=8, month=6 (Off-Peak)",
            "expected_result": "BR-01 drops weak rules; BR-03 caps at 5; BR-04 suppresses BTS items",
            "actual_result": f"Returned {len(recs)} items; weak & BTS items excluded; all 6 rules audited",
            "status": "PASS",
        }
    )


def test_cosine_similarity_sanity(
    synthetic_dataset: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    verification_log: list[dict[str, str]],
) -> None:
    """Test 7: Perfectly co-occurring pair yields cosine similarity 1.0."""
    catalogue, _, _ = synthetic_dataset
    controlled_matrix = pd.DataFrame(
        {
            "A4 Sketchbook": [True, True, False, False],
            "Acrylic Paint Set": [True, True, False, False],
            "Classic Fiction Novel": [False, False, True, True],
        },
        index=["B1", "B2", "B3", "B4"],
    )
    sim_model = ItemSimilarityRecommender(catalogue).fit(controlled_matrix)

    perfect_sim = float(sim_model.similarity_df.loc["A4 Sketchbook", "Acrylic Paint Set"])
    disjoint_sim = float(sim_model.similarity_df.loc["A4 Sketchbook", "Classic Fiction Novel"])

    assert perfect_sim == pytest.approx(1.0, abs=1e-6)
    assert disjoint_sim == pytest.approx(0.0, abs=1e-6)

    verification_log.append(
        {
            "test_id": "T-07",
            "test_name": "test_cosine_similarity_sanity",
            "input_summary": "4-basket matrix with 100% co-occurring pair and disjoint item",
            "expected_result": "Co-occurring pair similarity == 1.0; disjoint pair == 0.0",
            "actual_result": f"perfect_sim={perfect_sim:.4f}, disjoint_sim={disjoint_sim:.4f}",
            "status": "PASS",
        }
    )


def test_offline_evaluation_metrics(verification_log: list[dict[str, str]]) -> None:
    """Test 8: Deterministic sanity check on Hit Rate, Precision, and Coverage @ 1, 3, 5."""
    predictions = {
        "B1": ["ItemA", "ItemB", "ItemC", "ItemD", "ItemE"],  # hit @1, @3, @5
        "B2": ["ItemB", "ItemC", "ItemA", "ItemD", "ItemE"],  # hit @3, @5
        "B3": ["ItemC", "ItemD", "ItemE", "ItemF", "ItemA"],  # hit @5
        "B4": ["ItemB", "ItemC", "ItemD", "ItemE", "ItemF"],  # miss
    }
    hidden = {
        "B1": "ItemA",
        "B2": "ItemA",
        "B3": "ItemA",
        "B4": "ItemZ",
    }
    metrics = compute_offline_metrics(
        predictions_by_basket=predictions,
        hidden_items=hidden,
        catalog_size=10,
        ks=(1, 3, 5),
    )

    assert metrics["hit_rate_at_1"] == pytest.approx(0.25, abs=1e-4)
    assert metrics["hit_rate_at_3"] == pytest.approx(0.50, abs=1e-4)
    assert metrics["hit_rate_at_5"] == pytest.approx(0.75, abs=1e-4)
    assert metrics["precision_at_1"] == pytest.approx(0.25, abs=1e-4)
    assert metrics["precision_at_3"] == pytest.approx(0.50 / 3.0, abs=1e-4)
    assert metrics["precision_at_5"] == pytest.approx(0.75 / 5.0, abs=1e-4)
    # Unique items at @1: {ItemA, ItemB, ItemC} = 3/10 = 0.30
    assert metrics["coverage_at_1"] == pytest.approx(0.30, abs=1e-4)
    # Unique items at @5: {ItemA..ItemF} = 6/10 = 0.60
    assert metrics["coverage_at_5"] == pytest.approx(0.60, abs=1e-4)

    verification_log.append(
        {
            "test_id": ""
            "T-08",
            "test_name": "test_offline_evaluation_metrics",
            "input_summary": "4 mock baskets (hits at ranks 1, 3, 5, and miss), catalog_size=10",
            "expected_result": "HR@1=0.25, HR@3=0.50, HR@5=0.75, Cov@1=0.30, Cov@5=0.60",
            "actual_result": (
                f"HR@1={metrics['hit_rate_at_1']}, HR@3={metrics['hit_rate_at_3']}, "
                f"HR@5={metrics['hit_rate_at_5']}, Cov@1={metrics['coverage_at_1']}, "
                f"Cov@5={metrics['coverage_at_5']}"
            ),
            "status": "PASS",
        }
    )
"""Deterministic synthetic Book & Stationery Shop data generator for FolioLedger."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    CATALOGUE_PATH,
    DATA_DICTIONARY_PATH,
    NUM_BASKETS,
    NUM_CUSTOMERS,
    PEAK_MONTHS,
    PLANTED_BUNDLES_PATH,
    SAMPLE_TRANSACTIONS_PATH,
    SEED,
    TRANSACTIONS_PATH,
    ensure_directories,
)

# Exact 60 SKUs across 6 categories (10 items per category, prices $1.50-$35.00).
# Preserves required SKU-029 (Geometry Box) and SKU-041 (School Backpack).
RAW_CATALOGUE_SPEC: list[tuple[str, str, str, float, bool]] = [
    # 1. Textbooks & Exam Guides (SKU-001 to SKU-010)
    ("SKU-001", "Mathematics Textbook", "Textbooks & Exam Guides", 18.50, True),
    ("SKU-002", "Exam Past Papers Guide", "Textbooks & Exam Guides", 14.00, False),
    ("SKU-003", "Physics Fundamentals Textbook", "Textbooks & Exam Guides", 21.00, False),
    ("SKU-004", "Chemistry Lab & Theory Book", "Textbooks & Exam Guides", 19.50, False),
    ("SKU-005", "English Grammar Handbook", "Textbooks & Exam Guides", 13.50, False),
    ("SKU-006", "Computer Science Foundations", "Textbooks & Exam Guides", 22.00, False),
    ("SKU-007", "Biology Illustrated Textbook", "Textbooks & Exam Guides", 20.00, False),
    ("SKU-008", "Statistics Formula Compendium", "Textbooks & Exam Guides", 12.00, False),
    ("SKU-009", "World History Study Guide", "Textbooks & Exam Guides", 15.50, False),
    ("SKU-010", "Economics Revision Workbook", "Textbooks & Exam Guides", 16.00, False),
    # 2. Notebooks & Registers (SKU-011 to SKU-020)
    ("SKU-011", "Spiral Register 200p", "Notebooks & Registers", 4.20, True),
    ("SKU-012", "Ruled Notebook 120p", "Notebooks & Registers", 2.50, False),
    ("SKU-013", "Plastic Book Cover Roll", "Notebooks & Registers", 3.50, True),
    ("SKU-014", "Name Label Stickers", "Notebooks & Registers", 2.00, True),
    ("SKU-015", "Grid Graph Notebook 100p", "Notebooks & Registers", 3.10, False),
    ("SKU-016", "Hardcover Lab Journal", "Notebooks & Registers", 6.80, False),
    ("SKU-017", "A4 Loose Leaf Ream 500s", "Notebooks & Registers", 7.90, False),
    ("SKU-018", "Pocket Memo Pad", "Notebooks & Registers", 1.80, False),
    ("SKU-019", "Index Flashcards 100pk", "Notebooks & Registers", 3.40, False),
    ("SKU-020", "Subject Divider Tabs", "Notebooks & Registers", 2.60, False),
    # 3. Art & Geometry (SKU-021 to SKU-030) -- includes SKU-029 Geometry Box
    ("SKU-021", "A4 Sketchbook", "Art & Geometry", 5.50, False),
    ("SKU-022", "Acrylic Paint Set", "Art & Geometry", 11.00, False),
    ("SKU-023", "Paint Brush Pack", "Art & Geometry", 4.80, False),
    ("SKU-024", "Colored Pencils 24-Pack", "Art & Geometry", 6.20, False),
    ("SKU-025", "Oil Pastel Set 18-Color", "Art & Geometry", 5.40, False),
    ("SKU-026", "Watercolor Pan Palette", "Art & Geometry", 7.20, False),
    ("SKU-027", "Technical Drafting Compass", "Art & Geometry", 4.90, False),
    ("SKU-028", "T-Square Acrylic Ruler", "Art & Geometry", 5.80, False),
    ("SKU-029", "Geometry Box", "Art & Geometry", 6.50, True),
    ("SKU-030", "Canvas Board 3-Pack", "Art & Geometry", 9.50, False),
    # 4. Writing Instruments (SKU-031 to SKU-040)
    ("SKU-031", "Blue Ballpoint Pack", "Writing Instruments", 2.80, True),
    ("SKU-032", "Gel Pen Pack", "Writing Instruments", 3.20, False),
    ("SKU-033", "Highlighter Set", "Writing Instruments", 4.50, False),
    ("SKU-034", "Permanent Marker", "Writing Instruments", 2.20, True),
    ("SKU-035", "Correction Tape", "Writing Instruments", 2.40, False),
    ("SKU-036", "Sticky Notes Pad", "Writing Instruments", 1.90, False),
    ("SKU-037", "Mechanical Pencil 0.5mm", "Writing Instruments", 3.00, False),
    ("SKU-038", "HB Graphite Pencil 12pk", "Writing Instruments", 2.10, False),
    ("SKU-039", "Whiteboard Marker 4-Pack", "Writing Instruments", 4.60, False),
    ("SKU-040", "Fountain Pen Ink Cartridges", "Writing Instruments", 3.80, False),
    # 5. School Bags & Organizers (SKU-041 to SKU-050) -- includes SKU-041 School Backpack
    ("SKU-041", "School Backpack", "School Bags & Organizers", 28.00, True),
    ("SKU-042", "Canvas Pencil Pouch", "School Bags & Organizers", 5.50, False),
    ("SKU-043", "Expanding Document Folder", "School Bags & Organizers", 6.40, False),
    ("SKU-044", "Mesh Desk Organizer", "School Bags & Organizers", 12.50, False),
    ("SKU-045", "Ring Binder A4 2-Inch", "School Bags & Organizers", 5.20, False),
    ("SKU-046", "Insulated Lunch Bag", "School Bags & Organizers", 14.50, False),
    ("SKU-047", "Zippered Laptop Sleeve", "School Bags & Organizers", 18.00, False),
    ("SKU-048", "Acrylic Bookends Pair", "School Bags & Organizers", 11.50, False),
    ("SKU-049", "Clipboard Storage Case", "School Bags & Organizers", 8.90, False),
    ("SKU-050", "Rolling Trolley School Bag", "School Bags & Organizers", 34.50, False),
    # 6. Fiction & Reading (SKU-051 to SKU-060)
    ("SKU-051", "Classic Fiction Novel", "Fiction & Reading", 12.50, False),
    ("SKU-052", "Magnetic Bookmark", "Fiction & Reading", 2.20, False),
    ("SKU-053", "Reading Light Clip", "Fiction & Reading", 7.50, False),
    ("SKU-054", "Mystery Thriller Paperback", "Fiction & Reading", 11.80, False),
    ("SKU-055", "Science Fiction Anthology", "Fiction & Reading", 14.20, False),
    ("SKU-056", "Short Stories Collection", "Fiction & Reading", 10.50, False),
    ("SKU-057", "Poetry Pocket Edition", "Fiction & Reading", 8.50, False),
    ("SKU-058", "Adjustable Book Stand", "Fiction & Reading", 15.00, False),
    ("SKU-059", "Fabric Book Sleeve", "Fiction & Reading", 9.20, False),
    ("SKU-060", "Literary Quote Notebook", "Fiction & Reading", 6.00, False),
]


@dataclass(frozen=True)
class PlantedBundle:
    """Metadata describing a hidden synthetic co-purchase bundle."""

    bundle_id: str
    bundle_name: str
    scope: str
    prob: float
    peak_prob: float
    offpeak_prob: float
    items: list[str]


PLANTED_BUNDLES: list[PlantedBundle] = [
    PlantedBundle(
        bundle_id="01",
        bundle_name="01 BTS Starter Pack",
        scope="Peak Only",
        prob=0.28,
        peak_prob=0.28,
        offpeak_prob=0.00,
        items=[
            "School Backpack",
            "Plastic Book Cover Roll",
            "Name Label Stickers",
            "Geometry Box",
        ],
    ),
    PlantedBundle(
        bundle_id="02",
        bundle_name="02 Textbook & Register Pack",
        scope="Peak Only",
        prob=0.24,
        peak_prob=0.24,
        offpeak_prob=0.00,
        items=[
            "Mathematics Textbook",
            "Spiral Register 200p",
            "Blue Ballpoint Pack",
            "Permanent Marker",
        ],
    ),
    PlantedBundle(
        bundle_id="03",
        bundle_name="03 Exam Prep Bundle",
        scope="Year-Round",
        prob=0.15,
        peak_prob=0.15,
        offpeak_prob=0.15,
        items=[
            "Exam Past Papers Guide",
            "Highlighter Set",
            "Sticky Notes Pad",
        ],
    ),
    PlantedBundle(
        bundle_id="04",
        bundle_name="04 Art Studio Bundle",
        scope="Year-Round",
        prob=0.12,
        peak_prob=0.12,
        offpeak_prob=0.12,
        items=[
            "A4 Sketchbook",
            "Acrylic Paint Set",
            "Paint Brush Pack",
        ],
    ),
    PlantedBundle(
        bundle_id="05",
        bundle_name="05 Daily Study Bundle",
        scope="Year-Round",
        prob=0.18,
        peak_prob=0.18,
        offpeak_prob=0.18,
        items=[
            "Ruled Notebook 120p",
            "Gel Pen Pack",
            "Correction Tape",
        ],
    ),
    PlantedBundle(
        bundle_id="06",
        bundle_name="06 Reader's Corner",
        scope="Year-Round",
        prob=0.10,
        peak_prob=0.10,
        offpeak_prob=0.10,
        items=[
            "Classic Fiction Novel",
            "Magnetic Bookmark",
            "Reading Light Clip",
        ],
    ),
]


def build_product_catalogue() -> pd.DataFrame:
    """Return the exact 60-SKU FolioLedger product catalogue."""
    catalogue = pd.DataFrame(
        RAW_CATALOGUE_SPEC,
        columns=["product_id", "product_name", "category", "price", "is_seasonal_bts"],
    )
    catalogue["price"] = catalogue["price"].astype(float).round(2)
    catalogue["is_seasonal_bts"] = catalogue["is_seasonal_bts"].astype(bool)
    return catalogue


def get_planted_bundles() -> list[dict[str, Any]]:
    """Return planted bundle definitions as JSON-serializable dictionaries."""
    return [asdict(bundle) for bundle in PLANTED_BUNDLES]


def _days_in_month_2025(month: int) -> int:
    """Return the exact number of days in a given month of 2025 (non-leap year)."""
    start = datetime(2025, month, 1)
    next_month = datetime(2026, 1, 1) if month == 12 else datetime(2025, month + 1, 1)
    return (next_month - start).days


def generate_synthetic_transactions(
    catalogue: pd.DataFrame,
    num_baskets: int = NUM_BASKETS,
    num_customers: int = NUM_CUSTOMERS,
    seed: int = SEED,
    partial_drop_rate: float = 0.10,
) -> pd.DataFrame:
    """Generate deterministic retail transactions across 12 months of 2025.

    Args:
        catalogue: Product catalogue DataFrame with 60 SKUs.
        num_baskets: Total number of shopping baskets to simulate.
        num_customers: Number of unique customer IDs (CUST_0001..CUST_NNNN).
        seed: Fixed NumPy random seed for 100% reproducibility.
        partial_drop_rate: Per-item drop probability inside triggered bundles.

    Returns:
        Chronologically sorted line-item transactions DataFrame.
    """
    rng = np.random.default_rng(seed)

    # Monthly volume weights: strong Back-to-School surges in Mar, Apr, Aug, Sep
    month_choices = np.arange(1, 13)
    month_weights = np.array(
        [2.35 if m in PEAK_MONTHS else 1.0 for m in month_choices],
        dtype=float,
    )
    month_probs = month_weights / month_weights.sum()

    # Customer IDs with mildly skewed repeat-purchase frequencies
    customer_ids = np.array([f"CUST_{i:04d}" for i in range(1, num_customers + 1)])
    customer_raw_weights = rng.lognormal(mean=0.0, sigma=0.45, size=num_customers)
    customer_probs = customer_raw_weights / customer_raw_weights.sum()

    # Product metadata lookup
    product_names = catalogue["product_name"].to_numpy()
    product_meta: dict[str, dict[str, Any]] = {
        row["product_name"]: {
            "product_id": row["product_id"],
            "category": row["category"],
            "price": float(row["price"]),
            "is_seasonal_bts": bool(row["is_seasonal_bts"]),
        }
        for _, row in catalogue.iterrows()
    }

    # Popularity-weighted noise distributions (Peak vs. Off-Peak)
    # In Off-Peak, seasonal BTS items have reduced baseline noise weight and
    # cannot form Peak-Only bundles.
    base_popularity = rng.lognormal(mean=0.0, sigma=0.55, size=len(product_names))
    is_bts_mask = catalogue["is_seasonal_bts"].to_numpy(dtype=bool)

    peak_noise_weights = base_popularity.copy()
    peak_noise_probs = peak_noise_weights / peak_noise_weights.sum()

    offpeak_noise_weights = np.where(is_bts_mask, base_popularity * 0.15, base_popularity)
    offpeak_noise_probs = offpeak_noise_weights / offpeak_noise_weights.sum()

    peak_only_bundle_sets = [
        set(b.items) for b in PLANTED_BUNDLES if b.scope == "Peak Only"
    ]

    # Sample basket-level metadata upfront
    basket_months = rng.choice(month_choices, size=num_baskets, p=month_probs)
    basket_customers = rng.choice(customer_ids, size=num_baskets, p=customer_probs)

    basket_records: list[dict[str, Any]] = []
    for idx in range(num_baskets):
        month = int(basket_months[idx])
        is_peak = month in PEAK_MONTHS
        season = "Peak" if is_peak else "Off-Peak"
        day = int(rng.integers(1, _days_in_month_2025(month) + 1))
        hour = int(rng.integers(9, 21))
        minute = int(rng.integers(0, 60))
        second = int(rng.integers(0, 60))
        ts = datetime(2025, month, day, hour, minute, second)

        items_in_basket: set[str] = set()

        # 1. Trigger planted hidden bundles
        for bundle in PLANTED_BUNDLES:
            trigger_prob = bundle.peak_prob if is_peak else bundle.offpeak_prob
            if trigger_prob > 0.0 and rng.random() < trigger_prob:
                kept_items = [
                    item
                    for item in bundle.items
                    if rng.random() >= partial_drop_rate
                ]
                # Ensure a triggered bundle contributes at least 2 items
                if len(kept_items) < 2:
                    chosen = rng.choice(bundle.items, size=2, replace=False)
                    kept_items = [str(x) for x in chosen]
                items_in_basket.update(kept_items)

        # 2. Add 1 to 4 popularity-weighted random noise items
        # Weighted so overall mean basket size stays in ~3.8 to 4.5 items.
        n_noise = int(rng.choice([1, 2, 3, 4], p=[0.46, 0.34, 0.15, 0.05]))
        noise_probs = peak_noise_probs if is_peak else offpeak_noise_probs
        noise_candidates = rng.choice(
            product_names,
            size=min(n_noise + 3, len(product_names)),
            replace=False,
            p=noise_probs,
        )

        added_noise = 0
        for candidate in noise_candidates:
            cand_str = str(candidate)
            if cand_str in items_in_basket:
                continue
            # Preserve Peak-Only bundle exclusivity during Off-Peak months
            if not is_peak:
                prospective = items_in_basket | {cand_str}
                if any(
                    len(prospective.intersection(pb_set)) >= 2
                    for pb_set in peak_only_bundle_sets
                ):
                    continue
            items_in_basket.add(cand_str)
            added_noise += 1
            if added_noise >= n_noise:
                break

        # Guarantee every basket has at least 1 item
        if not items_in_basket:
            fallback_item = str(rng.choice(product_names, p=noise_probs))
            items_in_basket.add(fallback_item)

        basket_records.append(
            {
                "timestamp": ts,
                "month": month,
                "season": season,
                "customer_id": str(basket_customers[idx]),
                "items": sorted(items_in_basket),
            }
        )

    # Sort chronologically by timestamp for clean time-ordered IDs and splits
    basket_records.sort(key=lambda rec: (rec["timestamp"], rec["customer_id"]))

    rows: list[dict[str, Any]] = []
    txn_counter = 1
    for b_idx, rec in enumerate(basket_records, start=1):
        basket_id = f"BASK_{b_idx:05d}"
        ts_str = rec["timestamp"].strftime("%Y-%m-%d %H:%M:%S")
        for item_name in rec["items"]:
            meta = product_meta[item_name]
            qty = int(rng.choice([1, 2, 3], p=[0.84, 0.13, 0.03]))
            unit_price = meta["price"]
            total_price = round(qty * unit_price, 2)
            rows.append(
                {
                    "transaction_id": f"TXN_{txn_counter:06d}",
                    "basket_id": basket_id,
                    "customer_id": rec["customer_id"],
                    "timestamp": ts_str,
                    "month": rec["month"],
                    "season": rec["season"],
                    "product_id": meta["product_id"],
                    "product_name": item_name,
                    "category": meta["category"],
                    "quantity": qty,
                    "unit_price": unit_price,
                    "total_price": total_price,
                }
            )
            txn_counter += 1

    return pd.DataFrame(rows)


def build_data_dictionary(
    catalogue: pd.DataFrame,
    transactions: pd.DataFrame,
) -> pd.DataFrame:
    """Build a structured data dictionary for catalogue and transaction datasets."""
    cat_row = catalogue.iloc[0]
    txn_row = transactions.iloc[0]

    entries: list[dict[str, str]] = [
        {
            "column_name": "product_id",
            "dataset": "product_catalogue.csv",
            "data_type": "string",
            "description": "Unique SKU identifier (SKU-001 to SKU-060).",
            "example_value": str(cat_row["product_id"]),
        },
        {
            "column_name": "product_name",
            "dataset": "product_catalogue.csv",
            "data_type": "string",
            "description": "Human-readable retail product name.",
            "example_value": str(cat_row["product_name"]),
        },
        {
            "column_name": "category",
            "dataset": "product_catalogue.csv",
            "data_type": "string",
            "description": "Book and stationery department category (6 categories).",
            "example_value": str(cat_row["category"]),
        },
        {
            "column_name": "price",
            "dataset": "product_catalogue.csv",
            "data_type": "float",
            "description": "Unit retail price in USD ($1.50 to $35.00).",
            "example_value": f"{float(cat_row['price']):.2f}",
        },
        {
            "column_name": "is_seasonal_bts",
            "dataset": "product_catalogue.csv",
            "data_type": "bool",
            "description": "True if SKU belongs to Peak-Only Back-to-School bundles.",
            "example_value": str(bool(cat_row["is_seasonal_bts"])),
        },
        {
            "column_name": "transaction_id",
            "dataset": "transactions.csv",
            "data_type": "string",
            "description": "Unique line-item transaction identifier.",
            "example_value": str(txn_row["transaction_id"]),
        },
        {
            "column_name": "basket_id",
            "dataset": "transactions.csv",
            "data_type": "string",
            "description": "Unique shopping basket identifier grouping co-purchased items.",
            "example_value": str(txn_row["basket_id"]),
        },
        {
            "column_name": "customer_id",
            "dataset": "transactions.csv",
            "data_type": "string",
            "description": "Customer account ID (CUST_0001 to CUST_0300).",
            "example_value": str(txn_row["customer_id"]),
        },
        {
            "column_name": "timestamp",
            "dataset": "transactions.csv",
            "data_type": "datetime",
            "description": "Checkout date and time within calendar year 2025.",
            "example_value": str(txn_row["timestamp"]),
        },
        {
            "column_name": "month",
            "dataset": "transactions.csv",
            "data_type": "int",
            "description": "Calendar month number (1 to 12).",
            "example_value": str(int(txn_row["month"])),
        },
        {
            "column_name": "season",
            "dataset": "transactions.csv",
            "data_type": "string",
            "description": "Retail season label: Peak (Mar, Apr, Aug, Sep) or Off-Peak.",
            "example_value": str(txn_row["season"]),
        },
        {
            "column_name": "product_id",
            "dataset": "transactions.csv",
            "data_type": "string",
            "description": "Foreign key linking to product_catalogue.csv.",
            "example_value": str(txn_row["product_id"]),
        },
        {
            "column_name": "product_name",
            "dataset": "transactions.csv",
            "data_type": "string",
            "description": "Purchased product name.",
            "example_value": str(txn_row["product_name"]),
        },
        {
            "column_name": "category",
            "dataset": "transactions.csv",
            "data_type": "string",
            "description": "Product category at time of purchase.",
            "example_value": str(txn_row["category"]),
        },
        {
            "column_name": "quantity",
            "dataset": "transactions.csv",
            "data_type": "int",
            "description": "Number of units purchased for this line item.",
            "example_value": str(int(txn_row["quantity"])),
        },
        {
            "column_name": "unit_price",
            "dataset": "transactions.csv",
            "data_type": "float",
            "description": "Unit price in USD.",
            "example_value": f"{float(txn_row['unit_price']):.2f}",
        },
        {
            "column_name": "total_price",
            "dataset": "transactions.csv",
            "data_type": "float",
            "description": "Line-item revenue (quantity * unit_price).",
            "example_value": f"{float(txn_row['total_price']):.2f}",
        },
    ]
    return pd.DataFrame(entries)


def generate_and_save_all(
    num_baskets: int = NUM_BASKETS,
    num_customers: int = NUM_CUSTOMERS,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    """Generate and persist all synthetic datasets and metadata artifacts."""
    ensure_directories()
    catalogue = build_product_catalogue()
    transactions = generate_synthetic_transactions(
        catalogue=catalogue,
        num_baskets=num_baskets,
        num_customers=num_customers,
        seed=seed,
    )
    bundles = get_planted_bundles()
    data_dictionary = build_data_dictionary(catalogue, transactions)

    catalogue.to_csv(CATALOGUE_PATH, index=False)
    transactions.to_csv(TRANSACTIONS_PATH, index=False)
    transactions.head(200).to_csv(SAMPLE_TRANSACTIONS_PATH, index=False)
    data_dictionary.to_csv(DATA_DICTIONARY_PATH, index=False)

    with PLANTED_BUNDLES_PATH.open("w", encoding="utf-8") as fh:
        json.dump(bundles, fh, indent=2)

    return catalogue, transactions, bundles
"""Central configuration, constants, and path management for FolioLedger."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Directory structure
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
SAMPLE_DATA_DIR: Path = DATA_DIR / "sample"

OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
ARTIFACTS_DIR: Path = OUTPUTS_DIR / "artifacts"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"
REPORTS_DIR: Path = OUTPUTS_DIR / "reports"

# Canonical data & artifact paths
CATALOGUE_PATH: Path = RAW_DATA_DIR / "product_catalogue.csv"
TRANSACTIONS_PATH: Path = RAW_DATA_DIR / "transactions.csv"
UCI_XLSX_PATH: Path = RAW_DATA_DIR / "Online_Retail.xlsx"
UCI_CSV_PATH: Path = RAW_DATA_DIR / "Online_Retail.csv"

PLANTED_BUNDLES_PATH: Path = PROCESSED_DATA_DIR / "planted_bundles.json"
DATA_DICTIONARY_PATH: Path = PROCESSED_DATA_DIR / "data_dictionary.csv"
BASKET_MATRIX_PATH: Path = PROCESSED_DATA_DIR / "basket_matrix.parquet"
SAMPLE_TRANSACTIONS_PATH: Path = SAMPLE_DATA_DIR / "transactions_sample.csv"

SUPPORT_SENSITIVITY_PATH: Path = ARTIFACTS_DIR / "support_sensitivity.csv"
RULES_GLOBAL_PATH: Path = ARTIFACTS_DIR / "rules_global.csv"
RULES_PEAK_PATH: Path = ARTIFACTS_DIR / "rules_peak.csv"
RULES_OFFPEAK_PATH: Path = ARTIFACTS_DIR / "rules_offpeak.csv"
BUNDLE_RECOVERY_PATH: Path = ARTIFACTS_DIR / "bundle_recovery.json"
SIMILARITY_MATRIX_PATH: Path = ARTIFACTS_DIR / "similarity_matrix.parquet"
EVALUATION_RESULTS_PATH: Path = ARTIFACTS_DIR / "evaluation_results.csv"
UCI_TOP_RULES_PATH: Path = ARTIFACTS_DIR / "uci_top_rules.csv"

TOP10_RULES_PATH: Path = REPORTS_DIR / "top10_rules.csv"
BUSINESS_RULES_TABLE_PATH: Path = REPORTS_DIR / "business_rules_table.csv"
UCI_CLEANING_LOG_PATH: Path = REPORTS_DIR / "uci_cleaning_log.csv"
UCI_STATUS_PATH: Path = REPORTS_DIR / "uci_status.json"
TEST_VERIFICATION_TABLE_PATH: Path = REPORTS_DIR / "test_verification_table.csv"

# Core project constants
BRAND_NAME: str = "FolioLedger"
SEED: int = 42
NUM_BASKETS: int = 6000
NUM_CUSTOMERS: int = 300
PEAK_MONTHS: list[int] = [3, 4, 8, 9]
SUPPORT_GRID: list[float] = [0.01, 0.02, 0.03, 0.05]
DEFAULT_MIN_SUPPORT: float = 0.02
MIN_RULE_LIFT: float = 1.5
MIN_RULE_CONFIDENCE: float = 0.30
MAX_RECOMMENDATIONS: int = 5
MAX_SAME_CATEGORY: int = 2
UCI_CITATION: str = (
    "Chen, D. (2015). Online Retail. UCI Machine Learning Repository, "
    "https://doi.org/10.24432/C5BW33."
)
UCI_DOWNLOAD_URL: str = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00352/"
    "Online%20Retail.xlsx"
)

# Archival paper color palette for matplotlib figures
PALETTE: dict[str, str] = {
    "paper": "#F4F0E6",
    "panel": "#EBE5D8",
    "ink": "#1C1915",
    "terracotta": "#9A3412",
    "forest": "#2B4C3B",
    "sepia": "#6B5B45",
}


def ensure_directories() -> dict[str, Path]:
    """Create all required data and output directories if they do not exist.

    Returns:
        Mapping of directory keys to their resolved ``Path`` objects.
    """
    dirs: dict[str, Path] = {
        "raw": RAW_DATA_DIR,
        "processed": PROCESSED_DATA_DIR,
        "sample": SAMPLE_DATA_DIR,
        "artifacts": ARTIFACTS_DIR,
        "figures": FIGURES_DIR,
        "reports": REPORTS_DIR,
    }
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    return dirs
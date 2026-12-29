# FolioLedger: Product Recommendation (Market Basket) System

**Course:** DS-505 Data Mining, MNS University of Agriculture, Multan  
**Scenario 5:** Book and Stationery Shop (`DS-505-project-4635`)  
**Python Target:** Python 3.12 | **Seed:** `SEED = 42`

FolioLedger is a complete Market Basket Analysis and Season-Aware Product Recommendation system built for a Book and Stationery Shop. It pairs a deterministic Python data mining backend (6,000 baskets, 60 SKUs, Apriori vs. FP-Growth benchmarks, Global/Peak/Off-Peak rules, 6-rule Business Rules Engine, chronological 80/20 evaluation, and UCI Online Retail audit) with a 4-screen archival editorial Streamlit dashboard.

---

## Repository Directory Guide

```text
DS-505-project-4635/
├── .streamlit/
│   └── config.toml                 # Archival paper Streamlit theme defaults
├── app.py                          # Main 4-screen Streamlit dashboard entrypoint
├── data/
│   ├── raw/                        # product_catalogue.csv, transactions.csv, Online_Retail.xlsx (optional)
│   ├── processed/                  # planted_bundles.json, data_dictionary.csv, basket_matrix.parquet
│   └── sample/                     # transactions_sample.csv (first 200 rows)
├── notebooks/
│   └── ds505_project_walkthrough.ipynb
├── outputs/
│   ├── artifacts/                  # rules_*.csv, support_sensitivity.csv, bundle_recovery.json, similarity_matrix.parquet, evaluation_results.csv, uci_top_rules.csv
│   ├── figures/                    # 01..05 publication-grade 300-DPI archival figures
│   └── reports/                    # top10_rules.csv, business_rules_table.csv, uci_cleaning_log.csv, test_verification_table.csv
├── src/
│   ├── config.py
│   ├── generator.py
│   ├── uci_pipeline.py
│   ├── basket.py
│   ├── mining.py
│   ├── recommenders.py
│   ├── evaluation.py
│   ├── pipeline.py
│   ├── recommend.py
│   └── ui/
│       ├── __init__.py
│       ├── styles.py
│       ├── data_loader.py
│       ├── components.py
│       ├── page_storefront.py
│       ├── page_rule_explorer.py
│       ├── page_benchmarks.py
│       └── page_analytics.py
├── tests/
│   └── test_project.py
├── README.md
└── requirements.txt
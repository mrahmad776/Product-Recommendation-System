"""Basket matrix construction and publication-grade EDA visualizations."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    BASKET_MATRIX_PATH,
    FIGURES_DIR,
    PALETTE,
    PEAK_MONTHS,
    ensure_directories,
)

MONTH_LABELS: list[str] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]


def build_basket_matrix(
    transactions_df: pd.DataFrame,
    basket_col: str = "basket_id",
    item_col: str = "product_name",
) -> pd.DataFrame:
    """Convert line-item transactions into a boolean basket-by-item matrix.

    Args:
        transactions_df: Input DataFrame containing basket and item identifiers.
        basket_col: Column identifying each shopping basket.
        item_col: Column identifying each product/item.

    Returns:
        Boolean DataFrame with ``index = basket_col`` and ``columns = item_col``.
    """
    if transactions_df.empty:
        return pd.DataFrame(dtype=bool)

    matrix = (
        transactions_df.groupby([basket_col, item_col])
        .size()
        .unstack(fill_value=0)
        .gt(0)
        .astype(bool)
    )
    matrix = matrix.sort_index(axis=0).sort_index(axis=1)
    matrix.index.name = basket_col
    matrix.columns.name = None
    return matrix


def save_basket_matrix(
    basket_matrix: pd.DataFrame,
    output_path: Path = BASKET_MATRIX_PATH,
) -> Path:
    """Persist the boolean basket matrix to Parquet format."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    basket_matrix.to_parquet(output_path, engine="pyarrow")
    return output_path


def _apply_archival_style(ax: plt.Axes, fig: plt.Figure) -> None:
    """Apply the FolioLedger archival paper palette to a Matplotlib figure."""
    fig.patch.set_facecolor(PALETTE["paper"])
    ax.set_facecolor(PALETTE["panel"])
    ax.tick_params(colors=PALETTE["ink"], labelsize=10)
    ax.xaxis.label.set_color(PALETTE["ink"])
    ax.yaxis.label.set_color(PALETTE["ink"])
    ax.title.set_color(PALETTE["ink"])
    for spine_name, spine in ax.spines.items():
        if spine_name in ("top", "right"):
            spine.set_visible(False)
        else:
            spine.set_color(PALETTE["sepia"])
            spine.set_linewidth(0.9)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.45, color=PALETTE["sepia"])
    ax.set_axisbelow(True)


def generate_eda_figures(
    transactions_df: pd.DataFrame,
    basket_matrix: pd.DataFrame,
    output_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Generate and save the 4 archival 300-DPI EDA figures.

    Figures created:
        1. ``01_monthly_sales_seasonality.png``
        2. ``02_top10_products.png``
        3. ``03_basket_size_distribution.png``
        4. ``04_category_revenue_share.png``
    """
    ensure_directories()
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    # 1. Monthly Sales Seasonality (with Peak Season bands for Mar-Apr & Aug-Sep)
    monthly_baskets = (
        transactions_df.groupby("month")["basket_id"]
        .nunique()
        .reindex(range(1, 13), fill_value=0)
    )
    monthly_revenue = (
        transactions_df.groupby("month")["total_price"]
        .sum()
        .reindex(range(1, 13), fill_value=0.0)
    )

    fig, ax = plt.subplots(figsize=(10, 5.4), dpi=300)
    _apply_archival_style(ax, fig)

    # Shaded Back-to-School peak bands (Mar-Apr: indices 2..3, Aug-Sep: indices 7..8)
    ax.axvspan(1.5, 3.5, color=PALETTE["terracotta"], alpha=0.14, label="Back-to-School Peak Band")
    ax.axvspan(6.5, 8.5, color=PALETTE["terracotta"], alpha=0.14)

    bar_colors = [
        PALETTE["terracotta"] if m in PEAK_MONTHS else PALETTE["forest"]
        for m in range(1, 13)
    ]
    x_pos = np.arange(12)
    bars = ax.bar(x_pos, monthly_baskets.values, color=bar_colors, width=0.64, edgecolor=PALETTE["ink"], linewidth=0.6)

    for bar, rev in zip(bars, monthly_revenue.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 12,
            f"{int(bar.get_height())}\n(${rev:,.0f})",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color=PALETTE["ink"],
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(MONTH_LABELS)
    ax.set_ylabel("Number of Baskets", fontweight="bold")
    ax.set_xlabel("Month (2025)", fontweight="bold")
    ax.set_ylim(0, monthly_baskets.max() * 1.22)
    ax.set_title(
        "FolioLedger Monthly Basket Volume & Back-to-School Seasonality",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.legend(frameon=True, facecolor=PALETTE["paper"], edgecolor=PALETTE["sepia"], loc="upper right")
    fig.text(
        0.5,
        0.01,
        "Figure 1: Shaded Mar-Apr and Aug-Sep bands mark Back-to-School admission and new-term demand surges.",
        ha="center",
        fontsize=8.5,
        style="italic",
        color=PALETTE["sepia"],
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig1_path = output_dir / "01_monthly_sales_seasonality.png"
    fig.savefig(fig1_path, dpi=300, facecolor=fig.get_facecolor())
    plt.close(fig)
    saved_paths.append(fig1_path)

    # 2. Top 10 Products by Basket Frequency
    item_counts = basket_matrix.sum(axis=0).sort_values(ascending=False).head(10)
    top10_sorted = item_counts.sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(10, 5.4), dpi=300)
    _apply_archival_style(ax, fig)
    ax.grid(axis="x", linestyle="--", linewidth=0.6, alpha=0.45, color=PALETTE["sepia"])
    ax.grid(axis="y", visible=False)

    colors_top10 = [
        PALETTE["terracotta"] if idx >= 7 else PALETTE["forest"]
        for idx in range(len(top10_sorted))
    ]
    bars = ax.barh(
        top10_sorted.index,
        top10_sorted.values,
        color=colors_top10,
        edgecolor=PALETTE["ink"],
        linewidth=0.6,
        height=0.68,
    )
    total_baskets = len(basket_matrix)
    for bar in bars:
        val = int(bar.get_width())
        pct = (val / total_baskets) * 100.0 if total_baskets else 0.0
        ax.text(
            val + (top10_sorted.max() * 0.015),
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:,} ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=8.5,
            color=PALETTE["ink"],
        )

    ax.set_xlim(0, top10_sorted.max() * 1.18)
    ax.set_xlabel("Baskets Containing Item", fontweight="bold")
    ax.set_title(
        "Top 10 Most Frequently Purchased Products",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    fig.text(
        0.5,
        0.01,
        "Figure 2: Top 10 SKUs ranked by basket appearance count and support share across 6,000 baskets.",
        ha="center",
        fontsize=8.5,
        style="italic",
        color=PALETTE["sepia"],
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig2_path = output_dir / "02_top10_products.png"
    fig.savefig(fig2_path, dpi=300, facecolor=fig.get_facecolor())
    plt.close(fig)
    saved_paths.append(fig2_path)

    # 3. Basket Size Distribution with Vertical Dashed Mean Line
    basket_sizes = basket_matrix.sum(axis=1)
    mean_size = float(basket_sizes.mean())
    size_counts = basket_sizes.value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(10, 5.4), dpi=300)
    _apply_archival_style(ax, fig)

    ax.bar(
        size_counts.index,
        size_counts.values,
        color=PALETTE["forest"],
        edgecolor=PALETTE["ink"],
        linewidth=0.6,
        width=0.72,
    )
    ax.axvline(
        mean_size,
        color=PALETTE["terracotta"],
        linestyle="--",
        linewidth=2.0,
        label=f"Mean Basket Size = {mean_size:.2f} items",
    )
    ax.annotate(
        f"Mean: {mean_size:.2f} items",
        xy=(mean_size, size_counts.max() * 0.85),
        xytext=(mean_size + 0.8, size_counts.max() * 0.90),
        arrowprops={"arrowstyle": "->", "color": PALETTE["terracotta"], "lw": 1.3},
        fontsize=9.5,
        fontweight="bold",
        color=PALETTE["terracotta"],
    )

    ax.set_xticks(size_counts.index)
    ax.set_xlabel("Unique Items per Basket", fontweight="bold")
    ax.set_ylabel("Number of Baskets", fontweight="bold")
    ax.set_title(
        "Shopping Basket Size Distribution",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.legend(frameon=True, facecolor=PALETTE["paper"], edgecolor=PALETTE["sepia"])
    fig.text(
        0.5,
        0.01,
        "Figure 3: Distribution of unique items per basket across all 6,000 simulated transactions.",
        ha="center",
        fontsize=8.5,
        style="italic",
        color=PALETTE["sepia"],
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig3_path = output_dir / "03_basket_size_distribution.png"
    fig.savefig(fig3_path, dpi=300, facecolor=fig.get_facecolor())
    plt.close(fig)
    saved_paths.append(fig3_path)

    # 4. Category Revenue Share
    cat_rev = (
        transactions_df.groupby("category")["total_price"]
        .sum()
        .sort_values(ascending=True)
    )
    total_rev = float(cat_rev.sum())
    cat_pct = (cat_rev / total_rev) * 100.0 if total_rev > 0 else cat_rev * 0.0

    fig, ax = plt.subplots(figsize=(10, 5.4), dpi=300)
    _apply_archival_style(ax, fig)
    ax.grid(axis="x", linestyle="--", linewidth=0.6, alpha=0.45, color=PALETTE["sepia"])
    ax.grid(axis="y", visible=False)

    cat_colors = [
        PALETTE["sepia"],
        PALETTE["sepia"],
        PALETTE["forest"],
        PALETTE["forest"],
        PALETTE["terracotta"],
        PALETTE["terracotta"],
    ][: len(cat_rev)]
    bars = ax.barh(
        cat_rev.index,
        cat_pct.values,
        color=cat_colors,
        edgecolor=PALETTE["ink"],
        linewidth=0.6,
        height=0.62,
    )
    for bar, rev_val, pct_val in zip(bars, cat_rev.values, cat_pct.values):
        ax.text(
            bar.get_width() + 0.5,
            bar.get_y() + bar.get_height() / 2.0,
            f"{pct_val:.1f}% (${rev_val:,.0f})",
            va="center",
            ha="left",
            fontsize=8.8,
            color=PALETTE["ink"],
        )

    ax.set_xlim(0, cat_pct.max() * 1.28)
    ax.set_xlabel("Share of Total Revenue (%)", fontweight="bold")
    ax.set_title(
        "Category Revenue Share Across the 6 FolioLedger Departments",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    fig.text(
        0.5,
        0.01,
        f"Figure 4: Gross revenue contribution by category (Total 2025 Revenue: ${total_rev:,.2f}).",
        ha="center",
        fontsize=8.5,
        style="italic",
        color=PALETTE["sepia"],
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig4_path = output_dir / "04_category_revenue_share.png"
    fig.savefig(fig4_path, dpi=300, facecolor=fig.get_facecolor())
    plt.close(fig)
    saved_paths.append(fig4_path)

    return saved_paths
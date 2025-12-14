#!/usr/bin/env python3
"""
Generate test figures for validating LaTeX figure sizing.

This script creates dummy figures using the figure_utils module to demonstrate
proper sizing for the EDM article class two-column layout.

Usage:
    uv run python generate_test_figures.py
    latexmk -pdf test_figures.tex
"""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import sys

# Add parent directory to path to import from utils
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from utils.figure_utils import set_size, RCPARAMS, print_dimensions

# Output directory
OUTPUT_DIR = Path(__file__).parent / "test_figures"
OUTPUT_DIR.mkdir(exist_ok=True)


def create_sample_plot(ax, title="Sample Plot"):
    """Create a sample line plot with typical elements."""
    x = np.linspace(0, 10, 100)
    y1 = np.sin(x)
    y2 = np.cos(x)

    ax.plot(x, y1, label="Model A")
    ax.plot(x, y2, label="Model B")
    ax.set_xlabel("Feature Window (days)")
    ax.set_ylabel("F1 Score")
    ax.set_title(title)
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)


def create_bar_plot(ax, title="Bar Plot"):
    """Create a sample bar plot."""
    categories = ["RF", "XGB", "LSTM", "Ens"]
    values = [0.78, 0.81, 0.76, 0.83]

    ax.bar(categories, values, color=["#E24A33", "#348ABD", "#988ED5", "#8EBA42"])
    ax.set_xlabel("Model")
    ax.set_ylabel("AUC Score")
    ax.set_title(title)
    ax.set_ylim(0.7, 0.9)


def save_figure(fig, name):
    """Save figure in both PDF and PNG formats."""
    fig.savefig(OUTPUT_DIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Generated: {name}")


def generate_single_column_figures():
    """Generate single-column figure variants."""
    print("\nSingle-column figures (width=\\columnwidth):")

    # Standard golden ratio
    plt.style.use("ggplot")
    plt.rcParams.update(RCPARAMS["column"])

    figsize = set_size("column")
    print(figsize, "single_col")
    fig, ax = plt.subplots(figsize=figsize)
    create_sample_plot(ax, f"Column ({figsize[0]:.2f}\" × {figsize[1]:.2f}\")")
    plt.tight_layout()
    save_figure(fig, "single_col")

    # Taller variant (for legends below)
    figsize = set_size("column", aspect=0.8)  # Taller than golden
    print(figsize, "single_col_tall")
    fig, ax = plt.subplots(figsize=figsize)
    create_sample_plot(ax, f"Column Tall ({figsize[0]:.2f}\" × {figsize[1]:.2f}\")")
    plt.tight_layout()
    save_figure(fig, "single_col_tall")

    # Square (for heatmaps)
    figsize = set_size("column", aspect="square")
    print(figsize, "single_col_square")
    fig, ax = plt.subplots(figsize=figsize)
    data = np.random.rand(4, 4) * 0.3 + 0.6
    im = ax.imshow(data, cmap="YlOrRd", vmin=0.6, vmax=0.9)
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(["7d", "14d", "21d", "28d"])
    ax.set_yticklabels(["7d", "14d", "21d", "28d"])
    ax.set_xlabel("Prediction Window")
    ax.set_ylabel("Observation Window")
    ax.set_title("Square Heatmap")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center", fontsize=7)
    plt.tight_layout()
    save_figure(fig, "single_col_square")


def generate_full_width_figures():
    """Generate full-width figure variants."""
    print("\nFull-width figures (figure*, width=\\textwidth):")

    plt.style.use("ggplot")
    plt.rcParams.update(RCPARAMS["full"])

    # Standard golden ratio
    figsize = set_size("full")
    print(figsize, "full")
    fig, ax = plt.subplots(figsize=figsize)
    create_sample_plot(ax, f"Full Width ({figsize[0]:.2f}\" × {figsize[1]:.2f}\")")
    plt.tight_layout()
    save_figure(fig, "full_width")

    # Multi-panel (1 row, 3 columns)
    figsize = set_size("full", subplots=(1, 3))
    print(figsize, "full_width_3_subplots")
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    create_sample_plot(axes[0], "Panel A")
    create_bar_plot(axes[1], "Panel B")

    x = np.random.rand(50) * 10
    y = x * 0.5 + np.random.randn(50) * 2
    axes[2].scatter(x, y, alpha=0.6)
    axes[2].set_xlabel("Days Active")
    axes[2].set_ylabel("Completion Rate")
    axes[2].set_title("Panel C")

    plt.tight_layout()
    save_figure(fig, "full_width_multipanel")

    # 2x2 grid
    figsize = set_size("full", subplots=(2, 2))
    print(figsize, "full_width_2x2_subplots")
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    create_sample_plot(axes[0, 0], "A")
    create_bar_plot(axes[0, 1], "B")
    create_sample_plot(axes[1, 0], "C")
    create_bar_plot(axes[1, 1], "D")
    plt.tight_layout()
    save_figure(fig, "full_width_2x2")


def generate_subfigures():
    """Generate subfigure variants (half and third column)."""

    plt.style.use("ggplot")
    plt.rcParams.update(RCPARAMS["half"])

    figsize = set_size("column", fraction=0.48)
    print(figsize, "\nHalf-column subfigures (0.48\\columnwidth each):")
    for i, (plot_func, name) in enumerate([
        (create_sample_plot, "half_col_subfig_a"),
        (create_bar_plot, "half_col_subfig_b"),
    ]):
        fig, ax = plt.subplots(figsize=figsize)
        plot_func(ax, f"Sub {chr(65+i)} ({figsize[0]:.2f}\" × {figsize[1]:.2f}\")")
        plt.tight_layout()
        save_figure(fig, name)


    plt.rcParams.update(RCPARAMS["third"])

    figsize = set_size("column", fraction=0.32, aspect="square")
    print(figsize, "\nThird-column subfigures (0.32\\columnwidth each):")
    for i in range(3):
        fig, ax = plt.subplots(figsize=figsize)
        create_bar_plot(ax, f"{chr(65+i)}")
        plt.tight_layout()
        save_figure(fig, f"third_col_subfig_{chr(97+i)}")


def generate_comparison_variants():
    """Generate larger font variants for A/B comparison."""
    print("\n--- Alternative font size variants ---")

    # Larger fonts for single column (if default is too small)
    plt.style.use("ggplot")

    larger_column = {
        "font.size": 13,
        "axes.titlesize": 14,
        "axes.labelsize": 13,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
    }
    plt.rcParams.update(larger_column)

    figsize = set_size("column")
    print(figsize, "single_col_larger")
    fig, ax = plt.subplots(figsize=figsize)
    create_sample_plot(ax, "Column (Larger Fonts)")
    plt.tight_layout()
    save_figure(fig, "single_col_larger")

    # Larger fonts for half column
    larger_half = {
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
    }
    plt.rcParams.update(larger_half)

    figsize = set_size("column", fraction=0.48)
    print(figsize, "half_col_larger")
    fig, ax = plt.subplots(figsize=figsize)
    create_sample_plot(ax, "Half (Larger)")
    plt.tight_layout()
    save_figure(fig, "half_col_larger")

    # Larger fonts for third column
    larger_third = {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
    }
    plt.rcParams.update(larger_third)

    figsize = set_size("column", fraction=0.32, aspect="square")
    print(figsize, "third_col_larger")
    fig, ax = plt.subplots(figsize=figsize)
    create_bar_plot(ax, "Third (Larger)")
    plt.tight_layout()
    save_figure(fig, "third_col_larger")

    # Larger fonts for full width
    larger_full = {
        "font.size": 13,
        "axes.titlesize": 14,
        "axes.labelsize": 13,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
    }
    plt.rcParams.update(larger_full)

    figsize = set_size("full")
    print(figsize, "full_width_larger")
    fig, ax = plt.subplots(figsize=figsize)
    create_sample_plot(ax, "Full Width (Larger Fonts)")
    plt.tight_layout()
    save_figure(fig, "full_width_larger")


def main():
    print("=" * 60)
    print_dimensions()
    print("=" * 60)

    generate_single_column_figures()
    generate_full_width_figures()
    generate_subfigures()
    generate_comparison_variants()

    print(f"\n{'=' * 60}")
    print(f"Done! Output in: {OUTPUT_DIR}")
    print("\nNext steps:")
    print("  1. latexmk -pdf test_figures.tex")
    print("  2. Review test_figures.pdf")
    print("  3. Adjust RCPARAMS in figure_utils.py if needed")


if __name__ == "__main__":
    main()

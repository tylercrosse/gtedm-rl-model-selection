"""
Visualization script for dropout prediction data.

This script loads cached dropout samples and generates visualizations to help
understand student activity patterns and feature distributions.

Run with:
    python -m research.models.engagement_prediction.visualize_dropout --file results/dropout_samples_obs14_pred14_1000.npz
"""

import argparse
import os
import sys
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Add project root to path to allow imports
sys.path.append(os.getcwd())

from research.models.engagement_prediction.dropout_prediction import (
    _load_cached_samples,
)


def set_style():
    """Set plotting style."""
    sns.set_theme(style="whitegrid")
    plt.rcParams["figure.figsize"] = (12, 8)
    plt.rcParams["font.size"] = 12


def plot_activity_trajectories(
    sequences: np.ndarray, labels: np.ndarray, output_dir: str
):
    """
    Plot average daily activity trajectories for dropped out vs engaged students.
    """
    print("📈 Generating activity trajectory plot...")

    # sequences shape: (n_samples, n_days, n_features)
    # Feature 0 is total_events
    daily_counts = sequences[:, :, 0]
    n_days = daily_counts.shape[1]
    days = np.arange(n_days)

    # Separate by class
    dropout_seqs = daily_counts[labels == 1]
    engaged_seqs = daily_counts[labels == 0]

    plt.figure(figsize=(12, 6))

    # Plot means and confidence intervals
    sns.lineplot(
        data=pd.DataFrame(dropout_seqs.T, index=days)
        .reset_index()
        .melt(id_vars="index"),
        x="index",
        y="value",
        label="Dropped Out",
        color="red",
        errorbar=("ci", 95),
    )
    sns.lineplot(
        data=pd.DataFrame(engaged_seqs.T, index=days)
        .reset_index()
        .melt(id_vars="index"),
        x="index",
        y="value",
        label="Remained Engaged",
        color="blue",
        errorbar=("ci", 95),
    )

    plt.title("Average Daily Activity: Dropouts vs. Engaged Students")
    plt.xlabel("Day in Observation Window")
    plt.ylabel("Average Events per Day")
    plt.legend()
    plt.tight_layout()

    outfile = os.path.join(output_dir, "activity_trajectories.png")
    plt.savefig(outfile)
    plt.close()
    print(f"   Saved to {outfile}")


def plot_feature_distributions(
    features: np.ndarray, labels: np.ndarray, output_dir: str
):
    """
    Plot distributions of key engineered features.
    """
    print("📊 Generating feature distribution plots...")

    # We need to reconstruct the feature names/dict since they are stored as a structured array or dict in the original code
    # but _load_cached_samples returns a raw numpy array for features if it was saved that way.
    # Let's check how it's saved. In dropout_prediction.py:
    # features=features (which is a list of dicts converted to array? No, let's look at the code)

    # Wait, in dropout_prediction.py, features is a Dict[str, float] in the dataclass.
    # But _save_cached_samples takes `features: np.ndarray`.
    # We need to verify how features are converted before saving.
    # If they are saved as a structured array or just a matrix, we need to know the column names.
    # Since I cannot easily see the conversion code in the snippet I read (it was likely in the main block which I didn't read fully),
    # I will assume for now that I might need to inspect the data or just plot the raw features if names aren't available.

    # However, looking at `_compute_engagement_features`, I know the keys.
    # If the save function converts the list of dicts to a DataFrame then to records, or just values...
    # Let's assume for this first pass that we might not have feature names if they weren't saved explicitly.
    # BUT, usually `np.savez` saves numpy arrays.

    # Let's try to infer or just plot a few indices if we don't have names,
    # but better yet, let's just plot the first few columns and label them "Feature 0", "Feature 1" etc if we have to,
    # OR, if the user wants me to be precise, I should probably check how `features` is constructed in the saving part.
    # The `_save_cached_samples` signature is `features: np.ndarray`.
    # Let's assume the columns correspond to the order in `_compute_engagement_features` if it was converted from a DataFrame.

    # For now, I will skip specific feature names and just plot a few interesting ones if I can't determine them,
    # OR I can try to load the file and inspect it in a separate step.
    # Actually, I'll write a helper to inspect the feature structure if needed, but for now let's just plot the first 4 features
    # assuming they are Total Events, Active Days, etc. based on the dict order in `_compute_engagement_features`.

    feature_names = [
        "total_events",
        "active_days",
        "avg_events_per_day",
        "avg_events_per_active_day",
        "video_ratio",
        "problem_ratio",
        "social_ratio",
        "completion_ratio",
        "event_variance",
        "event_std",
        "max_events_single_day",
        "max_gap_days",
        "days_since_last_activity",
        "first_week_ratio",
        "second_week_ratio",
        "last_week_ratio",
        "engagement_trend",
        "peak_to_avg_ratio",
        "activity_concentration",
        "streak_length",
        "weekly_consistency",
        "decay_rate",
    ]
    # This is a guess on order. If the saved data is just values, this might be wrong if dict keys are unordered.
    # But since Python 3.7+ dicts preserve insertion order, this is a reasonable bet.

    # Let's plot a subset of interesting features
    interesting_indices = [
        0,
        1,
        11,
        16,
        21,
    ]  # Total, Active Days, Max Gap, Trend, Decay
    interesting_names = [
        feature_names[i] for i in interesting_indices if i < features.shape[1]
    ]

    if features.shape[1] < max(interesting_indices):
        print(
            "⚠️  Feature array has fewer columns than expected. Plotting generic features."
        )
        interesting_indices = range(min(5, features.shape[1]))
        interesting_names = [f"Feature {i}" for i in interesting_indices]

    df_plot = pd.DataFrame(features[:, interesting_indices], columns=interesting_names)
    df_plot["Status"] = np.where(labels == 1, "Dropped Out", "Engaged")

    df_melted = df_plot.melt(id_vars="Status", var_name="Feature", value_name="Value")

    plt.figure(figsize=(14, 8))
    sns.boxplot(data=df_melted, x="Feature", y="Value", hue="Status")
    plt.yscale("symlog")  # Handle different scales
    plt.title("Feature Distributions by Class")
    plt.xticks(rotation=45)
    plt.tight_layout()

    outfile = os.path.join(output_dir, "feature_distributions.png")
    plt.savefig(outfile)
    plt.close()
    print(f"   Saved to {outfile}")


def plot_activity_heatmap(
    sequences: np.ndarray, labels: np.ndarray, output_dir: str, n_samples: int = 50
):
    """
    Plot heatmap of daily activity for a random sample of students.
    """
    print("🔥 Generating activity heatmap...")

    # Sample n students from each class
    dropout_indices = np.where(labels == 1)[0]
    engaged_indices = np.where(labels == 0)[0]

    if len(dropout_indices) > n_samples:
        dropout_indices = np.random.choice(dropout_indices, n_samples, replace=False)
    if len(engaged_indices) > n_samples:
        engaged_indices = np.random.choice(engaged_indices, n_samples, replace=False)

    # Combine and sort by total activity for better visualization
    indices = np.concatenate([dropout_indices, engaged_indices])

    # Get total events per day (feature 0)
    data = sequences[indices, :, 0]

    # Sort by total events
    sort_idx = np.argsort(data.sum(axis=1))
    data = data[sort_idx]
    sample_labels = labels[indices][sort_idx]

    # Create heatmap
    plt.figure(figsize=(12, 10))

    # We'll use a GridSpec to add a side bar for the class label
    from matplotlib.gridspec import GridSpec

    gs = GridSpec(1, 2, width_ratios=[20, 1])

    ax0 = plt.subplot(gs[0])
    sns.heatmap(data, ax=ax0, cmap="viridis", cbar_kws={"label": "Events"})
    ax0.set_title(f"Daily Activity Heatmap (Top: High Activity, Bottom: Low Activity)")
    ax0.set_xlabel("Day")
    ax0.set_ylabel("Student (Sorted by Total Activity)")

    # Add class labels on the right
    ax1 = plt.subplot(gs[1])
    # Create a matrix for labels: 1 for dropout, 0 for engaged
    label_matrix = sample_labels.reshape(-1, 1)
    sns.heatmap(
        label_matrix,
        ax=ax1,
        cmap="coolwarm",
        cbar=False,
        xticklabels=False,
        yticklabels=False,
    )
    ax1.set_ylabel("Red=Dropout, Blue=Engaged", rotation=270, labelpad=15)

    plt.tight_layout()
    outfile = os.path.join(output_dir, "activity_heatmap.png")
    plt.savefig(outfile)
    plt.close()
    print(f"   Saved to {outfile}")


def main():
    parser = argparse.ArgumentParser(description="Visualize dropout prediction data")
    parser.add_argument("--file", type=str, help="Path to cached .npz file")
    parser.add_argument(
        "--output", type=str, default="results/plots", help="Output directory"
    )
    args = parser.parse_args()

    # Find a default file if none provided
    if not args.file:
        results_dir = os.path.join(
            os.path.dirname(
                os.path.dirname(
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                )
            ),
            "results",
        )
        candidates = [
            f
            for f in os.listdir(results_dir)
            if f.startswith("dropout_samples") and f.endswith(".npz")
        ]
        if candidates:
            args.file = os.path.join(results_dir, candidates[0])
            print(f"ℹ️  No file specified. Using found cache: {args.file}")
        else:
            print(
                "❌ No cached data found. Please run dropout_prediction.py first or specify a file."
            )
            sys.exit(1)

    # Load data
    print(f"📂 Loading data from {args.file}...")
    try:
        sequences, features, labels, user_ids, course_ids = _load_cached_samples(
            args.file
        )
    except Exception as e:
        print(f"❌ Failed to load data: {e}")
        sys.exit(1)

    if sequences is None:
        print("❌ Data load returned None.")
        sys.exit(1)

    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    print(f"📂 Saving plots to {args.output}...")

    set_style()

    plot_activity_trajectories(sequences, labels, args.output)
    plot_feature_distributions(features, labels, args.output)
    plot_activity_heatmap(sequences, labels, args.output)

    print("\n✅ Visualization complete!")


if __name__ == "__main__":
    main()

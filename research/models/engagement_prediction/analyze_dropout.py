"""
Dropout Prediction Analysis
============================

Helper script to analyze dropout prediction results, including:
- Feature importance visualization
- Model comparison
- Error analysis
- Threshold tuning for precision/recall tradeoff
"""

import argparse
import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_dropout_data(cache_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load cached dropout samples."""
    if not os.path.exists(cache_path):
        raise FileNotFoundError(f"Cache file not found: {cache_path}")

    data = np.load(cache_path, allow_pickle=True)
    sequences = data["sequences"]
    features = data["features"]
    labels = data["labels"]

    return sequences, features, labels


def plot_feature_importance(
    model: RandomForestClassifier,
    feature_names: List[str],
    top_n: int = 20,
    save_path: str = None,
):
    """Plot feature importance from trained Random Forest."""
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]

    plt.figure(figsize=(10, 8))
    plt.title(f"Top {top_n} Most Important Features for Dropout Prediction")
    plt.barh(range(top_n), importances[indices])
    plt.yticks(range(top_n), [feature_names[i] for i in indices])
    plt.xlabel("Feature Importance")
    plt.gca().invert_yaxis()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved feature importance plot to {save_path}")
    else:
        plt.show()


def plot_precision_recall_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    save_path: str = None,
):
    """Plot precision-recall curve for threshold tuning."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)

    plt.figure(figsize=(10, 6))
    plt.plot(recall, precision, linewidth=2)
    plt.xlabel("Recall (Sensitivity)")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve for Dropout Prediction")
    plt.grid(True, alpha=0.3)

    # Mark some key thresholds
    for threshold in [0.3, 0.5, 0.7]:
        idx = np.argmin(np.abs(thresholds - threshold))
        plt.plot(recall[idx], precision[idx], "ro", markersize=8)
        plt.annotate(
            f"t={threshold:.1f}",
            (recall[idx], precision[idx]),
            textcoords="offset points",
            xytext=(10, -5),
            fontsize=9,
        )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved precision-recall curve to {save_path}")
    else:
        plt.show()


def plot_roc_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    save_path: str = None,
):
    """Plot ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)

    plt.figure(figsize=(8, 8))
    plt.plot(fpr, tpr, linewidth=2, label="ROC Curve")
    plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Baseline")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve for Dropout Prediction")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved ROC curve to {save_path}")
    else:
        plt.show()


def analyze_errors(
    X: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    feature_names: List[str],
):
    """Analyze prediction errors to understand model weaknesses."""
    # False positives (predicted dropout, but stayed engaged)
    fp_mask = (y_true == 0) & (y_pred == 1)
    fp_features = X[fp_mask]

    # False negatives (predicted engaged, but dropped out)
    fn_mask = (y_true == 1) & (y_pred == 0)
    fn_features = X[fn_mask]

    # True positives (correctly predicted dropout)
    tp_mask = (y_true == 1) & (y_pred == 1)
    tp_features = X[tp_mask]

    # True negatives (correctly predicted engaged)
    tn_mask = (y_true == 0) & (y_pred == 0)
    tn_features = X[tn_mask]

    print("\n" + "=" * 70)
    print("ERROR ANALYSIS")
    print("=" * 70)
    print(f"False Positives (predicted dropout, stayed engaged): {fp_mask.sum()}")
    print(f"False Negatives (predicted engaged, dropped out): {fn_mask.sum()}")
    print(f"True Positives (correctly predicted dropout): {tp_mask.sum()}")
    print(f"True Negatives (correctly predicted engaged): {tn_mask.sum()}")

    if fp_mask.sum() > 0 and fn_mask.sum() > 0:
        print("\nKey Feature Differences (FP vs FN):")
        print("-" * 70)

        # Compare top features
        fp_means = fp_features.mean(axis=0)
        fn_means = fn_features.mean(axis=0)
        tp_means = tp_features.mean(axis=0)
        tn_means = tn_features.mean(axis=0)

        diffs = np.abs(fp_means - fn_means)
        top_diff_indices = np.argsort(diffs)[::-1][:10]

        for idx in top_diff_indices:
            print(
                f"  {feature_names[idx]:30s} | "
                f"FP: {fp_means[idx]:7.3f} | "
                f"FN: {fn_means[idx]:7.3f} | "
                f"TP: {tp_means[idx]:7.3f} | "
                f"TN: {tn_means[idx]:7.3f}"
            )


def print_threshold_analysis(y_true: np.ndarray, y_proba: np.ndarray):
    """Show how different thresholds affect precision/recall."""
    print("\n" + "=" * 70)
    print("THRESHOLD ANALYSIS")
    print("=" * 70)
    print("Adjust threshold to balance precision vs recall:")
    print("-" * 70)
    print(f"{'Threshold':>10} | {'Precision':>10} | {'Recall':>10} | {'F1':>10} | {'Accuracy':>10}")
    print("-" * 70)

    for threshold in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        y_pred = (y_proba >= threshold).astype(int)

        tp = ((y_true == 1) & (y_pred == 1)).sum()
        fp = ((y_true == 0) & (y_pred == 1)).sum()
        fn = ((y_true == 1) & (y_pred == 0)).sum()
        tn = ((y_true == 0) & (y_pred == 0)).sum()

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        accuracy = (tp + tn) / len(y_true)

        print(
            f"{threshold:10.1f} | {precision:10.3f} | {recall:10.3f} | {f1:10.3f} | {accuracy:10.3f}"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Analyze dropout prediction results"
    )
    parser.add_argument(
        "cache_path",
        type=str,
        help="Path to cached dropout samples (.npz)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/dropout_analysis",
        help="Directory to save analysis plots",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating plots",
    )

    args = parser.parse_args()

    # Load data
    print(f"Loading data from {args.cache_path}...")
    sequences, features, labels = load_dropout_data(args.cache_path)

    # Get feature names (reconstruct from first sample)
    print("\nTraining Random Forest for analysis...")
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, stratify=labels, random_state=42
    )

    # Train model
    rf_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)

    y_pred = rf_model.predict(X_test)
    y_proba = rf_model.predict_proba(X_test)[:, 1]

    print("\n" + "=" * 70)
    print("CLASSIFICATION REPORT")
    print("=" * 70)
    print(classification_report(
        y_test, y_pred,
        target_names=["Engaged", "Dropped Out"],
        zero_division=0,
    ))

    # Feature importance
    print("\n" + "=" * 70)
    print("TOP 15 MOST IMPORTANT FEATURES")
    print("=" * 70)

    # Generate feature names
    feature_names = [
        "active_days", "activity_concentration", "avg_events_per_active_day",
        "avg_events_per_day", "completion_per_problem_ratio", "completion_ratio",
        "days_since_last_activity", "decay_rate", "early_third_ratio",
        "engagement_trend", "event_std", "event_variance", "first_week_ratio",
        "last_week_ratio", "late_third_ratio", "max_events_single_day",
        "max_gap_days", "middle_third_ratio", "other_ratio", "peak_to_avg_ratio",
        "problem_per_video_ratio", "problem_ratio", "second_week_ratio",
        "social_ratio", "streak_length", "total_events", "unique_event_types",
        "video_ratio", "weekly_consistency"
    ]

    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1]

    for i in range(min(15, len(feature_names))):
        idx = indices[i]
        print(f"  {i+1:2d}. {feature_names[idx]:35s} {importances[idx]:.4f}")

    # Error analysis
    analyze_errors(X_test, y_test, y_pred, feature_names)

    # Threshold analysis
    print_threshold_analysis(y_test, y_proba)

    # Generate plots
    if not args.no_plots:
        os.makedirs(args.output_dir, exist_ok=True)

        print(f"\nGenerating plots in {args.output_dir}...")

        plot_feature_importance(
            rf_model,
            feature_names,
            top_n=20,
            save_path=os.path.join(args.output_dir, "feature_importance.png"),
        )

        plot_precision_recall_curve(
            y_test,
            y_proba,
            save_path=os.path.join(args.output_dir, "precision_recall.png"),
        )

        plot_roc_curve(
            y_test,
            y_proba,
            save_path=os.path.join(args.output_dir, "roc_curve.png"),
        )

    print("\n✅ Analysis complete!")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Window Length Ablation Study for Dropout Prediction
====================================================

This script evaluates dropout prediction performance across different
observation and prediction window combinations to validate the choice
of 14-day windows and explore temporal sensitivity.

Usage:
    python -m research.models.engagement_prediction.window_length_ablation

    # Or with custom sample size
    python -m research.models.engagement_prediction.window_length_ablation --sample-size 5000

    # Skip data generation if caches exist
    python -m research.models.engagement_prediction.window_length_ablation --skip-generation
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV

# Import from dropout_prediction module
try:
    from .dropout_prediction import (
        _load_cached_samples,
        _compute_engagement_features,
        _default_results_dir,
    )
except ImportError:
    from dropout_prediction import (
        _load_cached_samples,
        _compute_engagement_features,
        _default_results_dir,
    )


# Window configurations: (observation_days, prediction_days)
WINDOW_CONFIGS = [
    (7, 7),
    (7, 14),
    (7, 21),
    (7, 28),
    (14, 7),
    (14, 14),
    (14, 21),
    (14, 28),
    (21, 7),
    (21, 14),
    (21, 21),
    (21, 28),
    (28, 7),
    (28, 14),
    (28, 21),
    (28, 28),
]


def generate_cache_path(obs_days: int, pred_days: int, sample_size: int) -> str:
    """Generate cache file path for given window configuration."""
    results_dir = _default_results_dir()
    filename = f"dropout_samples_obs{obs_days}_pred{pred_days}_{sample_size}.npz"
    return os.path.join(results_dir, filename)


def generate_samples(obs_days: int, pred_days: int, sample_size: int, force: bool = False) -> bool:
    """
    Generate dropout samples for given window configuration.

    Returns:
        True if generation succeeded, False if cache exists and force=False
    """
    cache_path = generate_cache_path(obs_days, pred_days, sample_size)

    # Check if cache exists
    if os.path.exists(cache_path) and not force:
        print(f"✓ Cache exists: obs{obs_days}_pred{pred_days}")
        return True

    print(f"⏳ Generating: obs{obs_days}_pred{pred_days} ({sample_size} samples)...")

    try:
        # Call dropout_prediction.py as subprocess
        cmd = [
            sys.executable, "-m",
            "research.models.engagement_prediction.dropout_prediction",
            "--sample-size", str(sample_size),
            "--observation-days", str(obs_days),
            "--prediction-days", str(pred_days),
            "--cache-path", cache_path,
            "--skip-gru",  # Skip GRU training for speed
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=600  # 10 minute timeout
        )

        if result.returncode == 0:
            print(f"✓ Generated: obs{obs_days}_pred{pred_days}")
            return True
        else:
            print(f"✗ Failed: obs{obs_days}_pred{pred_days}")
            print(f"  Error: {result.stderr[-500:]}")  # Last 500 chars of error
            return False

    except subprocess.TimeoutExpired:
        print(f"✗ Timeout: obs{obs_days}_pred{pred_days}")
        return False
    except Exception as e:
        print(f"✗ Exception: obs{obs_days}_pred{pred_days}: {e}")
        return False


def train_baseline_models(
    features: np.ndarray,
    labels: np.ndarray,
    obs_days: int,
    pred_days: int
) -> Dict[str, float]:
    """
    Train baseline models on given features and labels.

    Returns:
        Dictionary of metrics for each model
    """
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, stratify=labels, random_state=42
    )

    results = {}

    # 1. Logistic Regression
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    lr = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
    lr.fit(X_train_scaled, y_train)
    y_pred = lr.predict(X_test_scaled)
    y_proba = lr.predict_proba(X_test_scaled)[:, 1]

    results['lr_acc'] = accuracy_score(y_test, y_pred)
    results['lr_auc'] = roc_auc_score(y_test, y_proba)
    results['lr_prauc'] = average_precision_score(y_test, y_proba)

    # 2. Random Forest
    rf = RandomForestClassifier(
        n_estimators=400,
        max_depth=16,
        min_samples_split=2,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    y_proba = rf.predict_proba(X_test)[:, 1]

    results['rf_acc'] = accuracy_score(y_test, y_pred)
    results['rf_auc'] = roc_auc_score(y_test, y_proba)
    results['rf_prauc'] = average_precision_score(y_test, y_proba)

    # 3. Gradient Boosting
    gb = GradientBoostingClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )
    gb.fit(X_train, y_train)
    y_pred = gb.predict(X_test)
    y_proba = gb.predict_proba(X_test)[:, 1]

    results['gb_acc'] = accuracy_score(y_test, y_pred)
    results['gb_auc'] = roc_auc_score(y_test, y_proba)
    results['gb_prauc'] = average_precision_score(y_test, y_proba)

    # 4. Calibrated RF
    rf_base = RandomForestClassifier(
        n_estimators=400,
        max_depth=16,
        min_samples_split=2,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    calib_rf = CalibratedClassifierCV(rf_base, method='isotonic', cv=3, n_jobs=-1)
    calib_rf.fit(X_train, y_train)
    y_pred = calib_rf.predict(X_test)
    y_proba = calib_rf.predict_proba(X_test)[:, 1]

    results['calib_rf_acc'] = accuracy_score(y_test, y_pred)
    results['calib_rf_auc'] = roc_auc_score(y_test, y_proba)
    results['calib_rf_prauc'] = average_precision_score(y_test, y_proba)

    # Add metadata
    results['obs_days'] = obs_days
    results['pred_days'] = pred_days
    results['dropout_rate'] = labels.mean()
    results['n_samples'] = len(labels)

    return results


def run_ablation_study(
    windows: List[Tuple[int, int]],
    sample_size: int,
    skip_generation: bool = False,
    force_regenerate: bool = False
) -> pd.DataFrame:
    """
    Run complete ablation study across all window configurations.

    Args:
        windows: List of (obs_days, pred_days) tuples
        sample_size: Number of samples per configuration
        skip_generation: Skip data generation phase
        force_regenerate: Force regeneration even if cache exists

    Returns:
        DataFrame with results for all configurations
    """
    print("=" * 80)
    print("Window Length Ablation Study for Dropout Prediction")
    print("=" * 80)
    print(f"Configurations: {len(windows)}")
    print(f"Sample size: {sample_size}")
    print("=" * 80)

    # Phase 1: Data Generation
    if not skip_generation:
        print("\n📦 Phase 1: Data Generation")
        print("-" * 80)

        for obs_days, pred_days in windows:
            generate_samples(obs_days, pred_days, sample_size, force=force_regenerate)

        print("\n✓ Data generation complete\n")
    else:
        print("\n⏭️  Skipping data generation phase\n")

    # Phase 2: Training
    print("\n🔄 Phase 2: Baseline Training")
    print("-" * 80)

    results_list = []

    for i, (obs_days, pred_days) in enumerate(windows, 1):
        print(f"[{i}/{len(windows)}] Training obs{obs_days}_pred{pred_days}...", end=" ")

        cache_path = generate_cache_path(obs_days, pred_days, sample_size)

        # Load cached samples
        try:
            cached = _load_cached_samples(cache_path)
            if cached is None:
                print("✗ Cache not found, skipping")
                continue

            sequences, features, labels, user_ids, course_ids = cached

            # Train baselines
            results = train_baseline_models(features, labels, obs_days, pred_days)
            results_list.append(results)

            # Print summary
            print(f"✓ (Calib RF: {results['calib_rf_acc']:.3f} acc)")

        except Exception as e:
            print(f"✗ Error: {e}")
            continue

    # Convert to DataFrame
    df = pd.DataFrame(results_list)

    return df


def print_results_table(df: pd.DataFrame):
    """Print formatted results table."""
    print("\n" + "=" * 80)
    print("RESULTS: Accuracy by Window Configuration")
    print("=" * 80)

    # Sort by observation days, then prediction days
    df_sorted = df.sort_values(['obs_days', 'pred_days'])

    # Create pivot table for accuracy
    print("\n📊 Accuracy Table (rows=observation, cols=prediction):\n")

    for model_name in ['lr', 'rf', 'gb', 'calib_rf']:
        print(f"\n{model_name.upper()} Accuracy:")
        pivot = df_sorted.pivot(
            index='obs_days',
            columns='pred_days',
            values=f'{model_name}_acc'
        )
        print(pivot.to_string(float_format=lambda x: f'{x:.3f}'))

    # Summary statistics
    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)

    # Best configuration per model
    print("\nBest Configuration per Model:")
    for model_name in ['lr', 'rf', 'gb', 'calib_rf']:
        best_idx = df[f'{model_name}_acc'].idxmax()
        best_row = df.iloc[best_idx]
        print(f"  {model_name.upper():12s}: obs={best_row['obs_days']:2.0f}d, pred={best_row['pred_days']:2.0f}d → acc={best_row[f'{model_name}_acc']:.3f}")

    # Performance by observation window (averaged over prediction windows)
    print("\nAverage Accuracy by Observation Window:")
    obs_summary = df.groupby('obs_days')[['lr_acc', 'rf_acc', 'gb_acc', 'calib_rf_acc']].mean()
    print(obs_summary.to_string(float_format=lambda x: f'{x:.3f}'))

    # Performance by prediction window (averaged over observation windows)
    print("\nAverage Accuracy by Prediction Window:")
    pred_summary = df.groupby('pred_days')[['lr_acc', 'rf_acc', 'gb_acc', 'calib_rf_acc']].mean()
    print(pred_summary.to_string(float_format=lambda x: f'{x:.3f}'))


def save_results(df: pd.DataFrame, output_dir: str):
    """Save results to CSV and generate visualizations."""
    os.makedirs(output_dir, exist_ok=True)

    # Save CSV
    csv_path = os.path.join(output_dir, "window_ablation_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n💾 Saved results to: {csv_path}")

    # Try to create heatmap visualization
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns

        # Create 2x2 subplot for each model
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        fig.suptitle('Dropout Prediction Accuracy by Window Configuration', fontsize=16, y=1.00)

        models = [
            ('lr_acc', 'Logistic Regression'),
            ('rf_acc', 'Random Forest'),
            ('gb_acc', 'Gradient Boosting'),
            ('calib_rf_acc', 'Calibrated RF')
        ]

        for ax, (metric, title) in zip(axes.flat, models):
            pivot = df.pivot(index='obs_days', columns='pred_days', values=metric)

            sns.heatmap(
                pivot,
                annot=True,
                fmt='.3f',
                cmap='RdYlGn',
                vmin=0.65,
                vmax=0.85,
                ax=ax,
                cbar_kws={'label': 'Accuracy'}
            )

            ax.set_title(title)
            ax.set_xlabel('Prediction Window (days)')
            ax.set_ylabel('Observation Window (days)')

        plt.tight_layout()

        # Save figure
        fig_path = os.path.join(output_dir, "window_ablation_heatmap.png")
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        print(f"📊 Saved heatmap to: {fig_path}")

        plt.close()

    except ImportError:
        print("⚠️  Matplotlib not available, skipping visualization")
    except Exception as e:
        print(f"⚠️  Could not create visualization: {e}")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Window length ablation study for dropout prediction"
    )
    parser.add_argument(
        '--sample-size',
        type=int,
        default=1000,
        help="Number of samples per window configuration (default: 1000)"
    )
    parser.add_argument(
        '--skip-generation',
        action='store_true',
        help="Skip data generation phase (use existing caches)"
    )
    parser.add_argument(
        '--force-regenerate',
        action='store_true',
        help="Force regeneration even if cache exists"
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help="Output directory for results (default: results/window_ablation/)"
    )

    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()

    # Set output directory
    if args.output_dir is None:
        results_dir = _default_results_dir()
        output_dir = os.path.join(results_dir, "window_ablation")
    else:
        output_dir = args.output_dir

    # Run ablation study
    df = run_ablation_study(
        windows=WINDOW_CONFIGS,
        sample_size=args.sample_size,
        skip_generation=args.skip_generation,
        force_regenerate=args.force_regenerate
    )

    # Print results
    print_results_table(df)

    # Save results
    save_results(df, output_dir)

    print("\n" + "=" * 80)
    print("✅ Window length ablation study complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()

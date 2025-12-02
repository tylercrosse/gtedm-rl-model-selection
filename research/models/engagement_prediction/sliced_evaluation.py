"""
Sliced evaluation by dropout risk bins to answer RQ3: When does dynamic selection help?

Analyzes:
- Which models perform best in low/mid/high dropout risk scenarios
- Whether DQN adapts to different risk levels
- Conditional accuracy by model selection and risk bin

Usage:
    uv run -m research.models.engagement_prediction.sliced_evaluation \
        --cache-path results/dropout_samples_obs14_pred14_1000.npz
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, Tuple

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RF_KWARGS = dict(
    n_estimators=400,
    max_depth=16,
    min_samples_split=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)
GB_KWARGS = dict(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=3,
    random_state=42,
)


def load_cache(cache_path: str) -> Tuple[np.ndarray, np.ndarray]:
    data = np.load(cache_path, allow_pickle=True)
    return data["features"], data["labels"]


def train_candidates(X_train, y_train):
    """Train all candidate models."""
    lr = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "lr",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )
    lr.fit(X_train, y_train)

    rf = RandomForestClassifier(**RF_KWARGS)
    rf.fit(X_train, y_train)

    gb = GradientBoostingClassifier(**GB_KWARGS)
    gb.fit(X_train, y_train)

    calib_rf = CalibratedClassifierCV(
        RandomForestClassifier(**RF_KWARGS),
        cv=3,
        method="isotonic",
    )
    calib_rf.fit(X_train, y_train)

    stacking = StackingClassifier(
        estimators=[
            ("lr", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
            ("rf", RandomForestClassifier(**RF_KWARGS)),
            ("gb", GradientBoostingClassifier(**GB_KWARGS)),
        ],
        final_estimator=LogisticRegression(max_iter=1000, random_state=42),
        cv=3,
        n_jobs=-1,
    )
    stacking.fit(X_train, y_train)

    return {
        "lr": lr,
        "rf": rf,
        "gb": gb,
        "calib_rf": calib_rf,
        "stacking": stacking,
    }


def get_dropout_risk_bins(probs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute dropout risk bins from model probabilities.

    Args:
        probs: (N, A) model probabilities

    Returns:
        mean_prob: (N,) mean probability across models
        risk_bins: (N,) bin labels (0=low, 1=mid, 2=high)
    """
    mean_prob = probs.mean(axis=1)
    risk_bins = np.zeros(len(mean_prob), dtype=int)
    risk_bins[mean_prob >= 0.33] = 1  # mid
    risk_bins[mean_prob >= 0.67] = 2  # high
    return mean_prob, risk_bins


def evaluate_sliced(
    models: Dict,
    X_test: np.ndarray,
    y_test: np.ndarray,
    scaler: StandardScaler,
) -> None:
    """Evaluate models on test set, sliced by dropout risk bins."""
    action_list = list(models.keys())
    X_test_scaled = scaler.transform(X_test)

    # Get predictions and probabilities
    probs = []
    preds = []
    for name in action_list:
        proba = models[name].predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        probs.append(proba)
        preds.append(pred)

    probs = np.stack(probs, axis=1)  # (N, A)
    preds = np.stack(preds, axis=1)  # (N, A)

    # Compute dropout risk bins
    mean_prob, risk_bins = get_dropout_risk_bins(probs)

    # Oracle: best model per sample
    true_label = y_test.reshape(-1, 1)
    label_mat = np.where(true_label == 1, probs, 1.0 - probs)
    oracle_actions = label_mat.argmax(axis=1)

    # Overall performance
    print("\n" + "=" * 80)
    print("OVERALL PERFORMANCE (All Test Samples)")
    print("=" * 80)
    print(f"{'Model':<15} {'Accuracy':>10} {'AUC-ROC':>10} {'Selection %':>12}")
    print("-" * 80)

    for i, name in enumerate(action_list):
        acc = accuracy_score(y_test, preds[:, i])
        auc = roc_auc_score(y_test, probs[:, i])
        oracle_pct = 100 * (oracle_actions == i).mean()
        print(f"{name:<15} {acc:>10.3f} {auc:>10.3f} {oracle_pct:>11.1f}%")

    # Oracle performance
    oracle_preds = preds[np.arange(len(y_test)), oracle_actions]
    oracle_acc = accuracy_score(y_test, oracle_preds)
    print("-" * 80)
    print(f"{'Oracle':<15} {oracle_acc:>10.3f} {'':>10} {'':>12}")

    # Sliced performance by risk bin
    bin_names = ["Low Risk (<0.33)", "Mid Risk (0.33-0.67)", "High Risk (>0.67)"]

    for bin_idx, bin_name in enumerate(bin_names):
        mask = risk_bins == bin_idx
        if mask.sum() == 0:
            continue

        print(f"\n" + "=" * 80)
        print(f"SLICED PERFORMANCE: {bin_name} (n={mask.sum()})")
        print("=" * 80)
        print(f"{'Model':<15} {'Accuracy':>10} {'Dropout Rate':>13} {'Oracle Select %':>16}")
        print("-" * 80)

        for i, name in enumerate(action_list):
            y_slice = y_test[mask]
            preds_slice = preds[mask, i]
            acc_slice = accuracy_score(y_slice, preds_slice)
            dropout_rate = y_slice.mean()
            oracle_select_pct = 100 * (oracle_actions[mask] == i).mean()

            marker = ""
            if oracle_select_pct > 25:  # Highlight models selected >25% by oracle in this bin
                marker = " **"

            print(
                f"{name:<15} {acc_slice:>10.3f} {dropout_rate:>13.3f} "
                f"{oracle_select_pct:>15.1f}%{marker}"
            )

        # Oracle in this slice
        oracle_preds_slice = oracle_preds[mask]
        y_slice = y_test[mask]
        oracle_acc_slice = accuracy_score(y_slice, oracle_preds_slice)
        print("-" * 80)
        print(f"{'Oracle':<15} {oracle_acc_slice:>10.3f} {y_slice.mean():>13.3f} {'100.0%':>16}")

        # Show mean probability in this bin
        print(f"\nMean dropout probability in this bin: {mean_prob[mask].mean():.3f} ± {mean_prob[mask].std():.3f}")

    # Analysis: Which models are selected most often per bin?
    print("\n" + "=" * 80)
    print("ORACLE MODEL SELECTION BY RISK BIN")
    print("=" * 80)
    print(f"{'Risk Bin':<20} {'LR %':>8} {'RF %':>8} {'GB %':>8} {'Calib RF %':>12} {'Stack %':>10}")
    print("-" * 80)

    for bin_idx, bin_name in enumerate(bin_names):
        mask = risk_bins == bin_idx
        if mask.sum() == 0:
            continue

        oracle_in_bin = oracle_actions[mask]
        counts = [(oracle_in_bin == i).sum() for i in range(len(action_list))]
        percentages = [100 * c / len(oracle_in_bin) for c in counts]

        print(
            f"{bin_name:<20} {percentages[0]:>7.1f}% {percentages[1]:>7.1f}% "
            f"{percentages[2]:>7.1f}% {percentages[3]:>11.1f}% {percentages[4]:>9.1f}%"
        )

    print("\n** = Model selected by oracle >25% in this bin (likely specialized for this risk level)")


def _parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cache-path",
        type=str,
        default="results/dropout_samples_obs14_pred14_1000.npz",
        help="Path to cached samples",
    )
    return ap.parse_args()


def main():
    args = _parse_args()
    if not os.path.exists(args.cache_path):
        raise FileNotFoundError(f"Cache not found: {args.cache_path}")

    print(f"Loading cached samples from: {args.cache_path}")
    X, y = load_cache(args.cache_path)
    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features | Dropout rate: {y.mean():.2%}")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    print(f"\nTrain: {len(y_train)} samples | Test: {len(y_test)} samples")

    # Train models
    print("\nTraining candidate models...")
    scaler = StandardScaler()
    scaler.fit(X_train)
    models = train_candidates(X_train, y_train)
    print("✓ Training complete")

    # Evaluate sliced
    evaluate_sliced(models, X_test, y_test, scaler)


if __name__ == "__main__":
    main()

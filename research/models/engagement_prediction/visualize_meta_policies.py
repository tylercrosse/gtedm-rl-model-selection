"""
Generate publication-ready visualizations for meta-policy analysis.

Creates three key figures:
1. Oracle action distribution by risk bin (stacked bar chart)
2. DQN vs Oracle action comparison (grouped bar chart)
3. Sliced performance heatmap (accuracy by model × risk bin)

Usage:
    uv run -m research.models.engagement_prediction.visualize_meta_policies \
        --cache-path results/dropout_samples_obs14_pred14_1000.npz \
        --output-dir results/figures
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from matplotlib.patches import Patch
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Import figure utilities
from utils.figure_utils import set_size, RCPARAMS

# Import DQN components
import sys
sys.path.insert(0, os.path.dirname(__file__))
from dqn_meta_v2 import QNet, build_buffer, train_candidates

# Set plotting style
plt.style.use("ggplot")
sns.set_palette("husl")
plt.rcParams.update(RCPARAMS["column"])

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

# Consistent color scheme
MODEL_COLORS = {
    "lr": "#e74c3c",       # Red
    "rf": "#3498db",       # Blue
    "gb": "#2ecc71",       # Green
    "calib_rf": "#f39c12", # Orange
    "stacking": "#9b59b6", # Purple
}

MODEL_LABELS = {
    "lr": "LR",
    "rf": "RF",
    "gb": "GB",
    "calib_rf": "Calib RF",
    "stacking": "Stack",
}


def load_cache(cache_path: str) -> Tuple[np.ndarray, np.ndarray]:
    data = np.load(cache_path, allow_pickle=True)
    return data["features"], data["labels"]


def get_dropout_risk_bins(probs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute dropout risk bins from model probabilities."""
    mean_prob = probs.mean(axis=1)
    risk_bins = np.zeros(len(mean_prob), dtype=int)
    risk_bins[mean_prob >= 0.33] = 1  # mid
    risk_bins[mean_prob >= 0.67] = 2  # high
    return mean_prob, risk_bins


def get_oracle_actions(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Get oracle actions (best model per sample)."""
    true_label = y.reshape(-1, 1)
    label_mat = np.where(true_label == 1, probs, 1.0 - probs)
    return label_mat.argmax(axis=1)


def train_dqn_policy(
    models: Dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    scaler: StandardScaler,
    reward_type: str = "logprob",
    n_folds: int = 4,
) -> QNet:
    """Train DQN policy and return trained model."""
    action_list = list(models.keys())

    # Build offline buffer via CV
    kfold = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    buffers = []

    for train_idx, val_idx in kfold.split(X_train, y_train):
        X_fold_train, X_fold_val = X_train[train_idx], X_train[val_idx]
        y_fold_train, y_fold_val = y_train[train_idx], y_train[val_idx]

        # Train models on this fold
        fold_models = train_candidates(X_fold_train, y_fold_train)

        # Scale validation fold
        X_fold_val_scaled = scaler.transform(X_fold_val)

        # Build buffer
        buffer = build_buffer(
            fold_models,
            X_fold_val,
            X_fold_val_scaled,
            y_fold_val,
            reward_type=reward_type,
        )
        buffers.append(buffer)

    # Merge buffers
    all_states = np.concatenate([b.states for b in buffers], axis=0)
    all_actions = np.concatenate([b.actions for b in buffers], axis=0)
    all_rewards = np.concatenate([b.rewards for b in buffers], axis=0)

    # Train DQN
    state_dim = all_states.shape[1]
    n_actions = len(action_list)

    dqn_model = QNet(state_dim, n_actions)
    optimizer = torch.optim.Adam(dqn_model.parameters(), lr=1e-3)
    target_model = QNet(state_dim, n_actions)
    target_model.load_state_dict(dqn_model.state_dict())

    # Training loop
    batch_size = 64
    n_epochs = 50
    tau = 0.05

    for epoch in range(n_epochs):
        indices = np.random.permutation(len(all_states))

        for i in range(0, len(all_states), batch_size):
            batch_idx = indices[i : i + batch_size]

            states_batch = torch.from_numpy(all_states[batch_idx]).float()
            actions_batch = torch.from_numpy(all_actions[batch_idx]).long()
            rewards_batch = torch.from_numpy(all_rewards[batch_idx]).float()

            # Q-learning update
            q_vals = dqn_model(states_batch)
            q_selected = q_vals.gather(1, actions_batch.unsqueeze(1)).squeeze(1)

            loss = torch.nn.functional.mse_loss(q_selected, rewards_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Soft update target network
            for target_param, param in zip(target_model.parameters(), dqn_model.parameters()):
                target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)

    return dqn_model


def get_dqn_actions(
    dqn_model: QNet,
    models: Dict,
    X_test: np.ndarray,
    scaler: StandardScaler,
    action_list: list,
) -> np.ndarray:
    """Get DQN actions for test set."""
    X_test_scaled = scaler.transform(X_test)

    # Get model probabilities
    test_probs = []
    for name in action_list:
        test_probs.append(models[name].predict_proba(X_test)[:, 1])
    test_probs = np.stack(test_probs, axis=1)

    # Add dropout-risk bin features
    mean_prob = test_probs.mean(axis=1, keepdims=True)
    dropout_risk_bin = np.zeros((len(mean_prob), 3))
    low_risk = mean_prob.flatten() < 0.33
    high_risk = mean_prob.flatten() > 0.67
    mid_risk = ~low_risk & ~high_risk
    dropout_risk_bin[low_risk, 0] = 1
    dropout_risk_bin[mid_risk, 1] = 1
    dropout_risk_bin[high_risk, 2] = 1

    # Build test states
    test_states = np.concatenate([X_test_scaled, test_probs, mean_prob, dropout_risk_bin], axis=1)

    # Get DQN actions
    with torch.no_grad():
        q_vals = dqn_model(torch.from_numpy(test_states).float())
        test_actions = q_vals.argmax(dim=1).numpy()

    return test_actions


def visualize_oracle_by_risk_bin(
    probs: np.ndarray,
    y_test: np.ndarray,
    action_list: list,
    output_path: str,
):
    """Figure 1: Oracle action distribution by risk bin (stacked bar chart)."""
    mean_prob, risk_bins = get_dropout_risk_bins(probs)
    oracle_actions = get_oracle_actions(probs, y_test)

    bin_names = ["Low Risk\n(<0.33)", "Mid Risk\n(0.33-0.67)", "High Risk\n(>0.67)"]

    # Compute percentages per bin
    data = []
    for bin_idx in range(3):
        mask = risk_bins == bin_idx
        if mask.sum() == 0:
            continue

        oracle_in_bin = oracle_actions[mask]
        counts = [(oracle_in_bin == i).sum() for i in range(len(action_list))]
        percentages = [100 * c / len(oracle_in_bin) for c in counts]
        data.append(percentages)

    data = np.array(data).T  # (n_actions, n_bins)

    # Create stacked bar chart
    fig, ax = plt.subplots(figsize=set_size("column"))

    x = np.arange(len(bin_names))
    width = 0.6

    bottom = np.zeros(len(bin_names))
    for i, name in enumerate(action_list):
        ax.bar(
            x,
            data[i],
            width,
            label=MODEL_LABELS[name],
            bottom=bottom,
            color=MODEL_COLORS[name],
        )
        bottom += data[i]

    ax.set_ylabel("Oracle Selection (%)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Dropout Risk Bin", fontsize=12, fontweight="bold")
    ax.set_title("Oracle Model Selection by Risk Level", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(bin_names)
    ax.legend(loc="upper left", frameon=True, fontsize=10)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    # Save PDF version too
    pdf_path = output_path.with_suffix('.pdf')
    plt.savefig(pdf_path, bbox_inches="tight")
    print(f"✓ Saved: {output_path}")
    plt.close()


def visualize_policy_comparison(
    oracle_dist: np.ndarray,
    dqn_logprob_dist: np.ndarray,
    dqn_hybrid_dist: np.ndarray,
    action_list: list,
    output_path: str,
):
    """Figure 2: DQN vs Oracle action comparison (grouped bar chart)."""
    fig, ax = plt.subplots(figsize=set_size("column", aspect=0.7))

    x = np.arange(len(action_list))
    width = 0.25

    ax.bar(
        x - width,
        oracle_dist,
        width,
        label="Oracle",
        color="#2c3e50",
        alpha=0.8,
    )
    ax.bar(
        x,
        dqn_logprob_dist,
        width,
        label="DQN (logprob)",
        color="#e74c3c",
        alpha=0.8,
    )
    ax.bar(
        x + width,
        dqn_hybrid_dist,
        width,
        label="DQN (hybrid)",
        color="#3498db",
        alpha=0.8,
    )

    ax.set_ylabel("Selection Frequency (%)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Model", fontsize=12, fontweight="bold")
    ax.set_title("Policy Action Distribution Comparison", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[name] for name in action_list])
    ax.legend(fontsize=11, frameon=True)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_ylim(0, max(max(oracle_dist), max(dqn_logprob_dist), max(dqn_hybrid_dist)) * 1.1)

    # Add value labels on bars
    for i, (o, l, h) in enumerate(zip(oracle_dist, dqn_logprob_dist, dqn_hybrid_dist)):
        if o > 2:
            ax.text(i - width, o + 1, f"{o:.1f}", ha="center", va="bottom", fontsize=9)
        if l > 2:
            ax.text(i, l + 1, f"{l:.1f}", ha="center", va="bottom", fontsize=9)
        if h > 2:
            ax.text(i + width, h + 1, f"{h:.1f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    # Save PDF version too
    pdf_path = output_path.with_suffix('.pdf')
    plt.savefig(pdf_path, bbox_inches="tight")
    print(f"✓ Saved: {output_path}")
    plt.close()


def visualize_sliced_performance(
    probs: np.ndarray,
    preds: np.ndarray,
    y_test: np.ndarray,
    action_list: list,
    output_path: str,
):
    """Figure 3: Sliced performance heatmap (accuracy by model × risk bin)."""
    mean_prob, risk_bins = get_dropout_risk_bins(probs)

    bin_names = ["Low Risk\n(<0.33)", "Mid Risk\n(0.33-0.67)", "High Risk\n(>0.67)"]

    # Compute accuracy matrix: (n_models, n_bins)
    acc_matrix = np.zeros((len(action_list), 3))

    for bin_idx in range(3):
        mask = risk_bins == bin_idx
        if mask.sum() == 0:
            acc_matrix[:, bin_idx] = np.nan
            continue

        y_slice = y_test[mask]
        for i, name in enumerate(action_list):
            preds_slice = preds[mask, i]
            acc_matrix[i, bin_idx] = accuracy_score(y_slice, preds_slice)

    # Create heatmap
    fig, ax = plt.subplots(figsize=set_size("column", aspect=0.8))

    sns.heatmap(
        acc_matrix,
        annot=True,
        fmt=".3f",
        cmap="RdYlGn",
        vmin=0.4,
        vmax=0.9,
        cbar_kws={"label": "Accuracy"},
        xticklabels=bin_names,
        yticklabels=[MODEL_LABELS[name] for name in action_list],
        linewidths=1,
        linecolor="white",
        ax=ax,
    )

    ax.set_title("Model Performance by Dropout Risk Level", fontsize=14, fontweight="bold")
    ax.set_xlabel("Risk Bin", fontsize=12, fontweight="bold")
    ax.set_ylabel("Model", fontsize=12, fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    # Save PDF version too
    pdf_path = output_path.with_suffix('.pdf')
    plt.savefig(pdf_path, bbox_inches="tight")
    print(f"✓ Saved: {output_path}")
    plt.close()


def _parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cache-path",
        type=str,
        default="results/dropout_samples_obs14_pred14_1000.npz",
        help="Path to cached samples",
    )
    ap.add_argument(
        "--output-dir",
        type=str,
        default="results/figures",
        help="Directory to save figures",
    )
    return ap.parse_args()


def main():
    args = _parse_args()

    if not os.path.exists(args.cache_path):
        raise FileNotFoundError(f"Cache not found: {args.cache_path}")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading cached samples from: {args.cache_path}")
    X, y = load_cache(args.cache_path)
    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features | Dropout rate: {y.mean():.2%}")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"\nTrain: {len(y_train)} samples | Test: {len(y_test)} samples")

    # Train baseline models
    print("\nTraining baseline models...")
    scaler = StandardScaler()
    scaler.fit(X_train)
    models = train_candidates(X_train, y_train)
    action_list = list(models.keys())
    print("✓ Baselines trained")

    # Get test probabilities and predictions
    print("\nComputing test set probabilities...")
    test_probs = []
    test_preds = []
    for name in action_list:
        proba = models[name].predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        test_probs.append(proba)
        test_preds.append(pred)

    test_probs = np.stack(test_probs, axis=1)
    test_preds = np.stack(test_preds, axis=1)

    # Get oracle distribution
    oracle_actions = get_oracle_actions(test_probs, y_test)
    oracle_dist = np.array([100 * (oracle_actions == i).mean() for i in range(len(action_list))])

    # Train DQN policies
    print("\nTraining DQN (logprob)...")
    dqn_logprob = train_dqn_policy(models, X_train, y_train, scaler, reward_type="logprob")
    dqn_logprob_actions = get_dqn_actions(dqn_logprob, models, X_test, scaler, action_list)
    dqn_logprob_dist = np.array([100 * (dqn_logprob_actions == i).mean() for i in range(len(action_list))])
    print("✓ DQN (logprob) trained")

    print("\nTraining DQN (hybrid)...")
    dqn_hybrid = train_dqn_policy(models, X_train, y_train, scaler, reward_type="hybrid")
    dqn_hybrid_actions = get_dqn_actions(dqn_hybrid, models, X_test, scaler, action_list)
    dqn_hybrid_dist = np.array([100 * (dqn_hybrid_actions == i).mean() for i in range(len(action_list))])
    print("✓ DQN (hybrid) trained")

    # Generate visualizations
    print("\nGenerating visualizations...")

    # Figure 1: Oracle by risk bin
    visualize_oracle_by_risk_bin(
        test_probs,
        y_test,
        action_list,
        output_dir / "oracle_by_risk_bin_col.png",
    )

    # Figure 2: Policy comparison
    visualize_policy_comparison(
        oracle_dist,
        dqn_logprob_dist,
        dqn_hybrid_dist,
        action_list,
        output_dir / "policy_comparison_col.png",
    )

    # Figure 3: Sliced performance heatmap
    visualize_sliced_performance(
        test_probs,
        test_preds,
        y_test,
        action_list,
        output_dir / "sliced_performance_heatmap_col.png",
    )

    print(f"\n✓ All visualizations saved to: {output_dir}")

    # Print summary statistics
    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)
    print(f"\nOracle distribution:")
    for i, name in enumerate(action_list):
        print(f"  {MODEL_LABELS[name]:<10} {oracle_dist[i]:>6.1f}%")

    print(f"\nDQN (logprob) distribution:")
    for i, name in enumerate(action_list):
        print(f"  {MODEL_LABELS[name]:<10} {dqn_logprob_dist[i]:>6.1f}%")

    print(f"\nDQN (hybrid) distribution:")
    for i, name in enumerate(action_list):
        print(f"  {MODEL_LABELS[name]:<10} {dqn_hybrid_dist[i]:>6.1f}%")


if __name__ == "__main__":
    main()

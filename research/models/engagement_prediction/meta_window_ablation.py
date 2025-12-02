#!/usr/bin/env python3
"""
Meta-Learning Window Ablation Study
====================================

Evaluates meta-learning models (oracle, DQN, contextual bandit) across
different observation/prediction window configurations to understand:
1. Does meta-learner advantage vary with window choice?
2. Are certain windows more amenable to dynamic selection?
3. How does oracle upper bound change across windows?

Usage:
    python -m research.models.engagement_prediction.meta_window_ablation

    # Or specify custom configurations
    python -m research.models.engagement_prediction.meta_window_ablation --windows 7,14 14,14 28,7
"""

import argparse
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.optim as optim

# Helper functions (duplicated from dropout_prediction to avoid import issues)
def _default_results_dir() -> str:
    """Get default results directory."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(script_dir))), "results"
    )


def _load_cached_samples(
    cache_path: str,
) -> tuple:
    """Load cached dropout samples if available."""
    if not os.path.exists(cache_path):
        return None

    data = np.load(cache_path, allow_pickle=True)
    sequences = data["sequences"]
    features = data["features"]
    labels = data["labels"]
    user_ids = data["user_ids"].tolist()
    course_ids = data["course_ids"].tolist()

    print(f"📦 Loaded {len(labels)} cached samples from {cache_path}")
    return sequences, features, labels, user_ids, course_ids


class SimpleQNetwork(nn.Module):
    """Simple Q-network for meta-learning."""
    def __init__(self, state_dim: int, n_actions: int, hidden_dims: List[int] = [128, 64]):
        super().__init__()

        layers = []
        prev_dim = state_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, n_actions))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


# Default window configurations (same as baseline ablation)
DEFAULT_WINDOWS = [
    (7, 7), (7, 14), (7, 21), (7, 28),
    (14, 7), (14, 14), (14, 21), (14, 28),
    (21, 7), (21, 14), (21, 21), (21, 28),
    (28, 7), (28, 14), (28, 21), (28, 28),
]


def generate_cache_path(obs_days: int, pred_days: int, sample_size: int) -> str:
    """Generate cache file path for given window configuration."""
    results_dir = _default_results_dir()
    filename = f"dropout_samples_obs{obs_days}_pred{pred_days}_{sample_size}.npz"
    return os.path.join(results_dir, filename)


def compute_oracle_performance(
    probabilities: np.ndarray,
    labels: np.ndarray
) -> Dict[str, float]:
    """
    Compute oracle (best model per sample) performance.

    Args:
        probabilities: Shape (n_samples, n_models)
        labels: Shape (n_samples,)

    Returns:
        Dictionary with oracle metrics
    """
    n_samples, n_models = probabilities.shape

    # For each sample, find which model would be correct
    # A model is "correct" if (prob > 0.5 and label == 1) or (prob < 0.5 and label == 0)
    predictions = (probabilities > 0.5).astype(int)
    correct_per_model = (predictions == labels[:, np.newaxis]).astype(int)

    # Oracle picks the best model per sample
    oracle_correct = correct_per_model.max(axis=1)
    oracle_accuracy = oracle_correct.mean()

    # Count which models were selected
    oracle_actions = correct_per_model.argmax(axis=1)
    action_distribution = np.bincount(oracle_actions, minlength=n_models) / n_samples

    # Oracle's selected probabilities
    oracle_probs = probabilities[np.arange(n_samples), oracle_actions]

    return {
        'oracle_accuracy': oracle_accuracy,
        'oracle_action_dist': action_distribution,
        'oracle_mean_prob': oracle_probs.mean(),
    }


def train_simple_dqn(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    train_probs: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    test_probs: np.ndarray,
    n_models: int = 5,
    epochs: int = 50,
    lr: float = 1e-3,
    device: str = 'cpu'
) -> Dict[str, float]:
    """
    Train a simple DQN with logprob reward (no risk bins for speed).

    Returns:
        Dictionary with test performance metrics
    """
    # Scale features
    scaler = StandardScaler()
    train_features_scaled = scaler.fit_transform(train_features)
    test_features_scaled = scaler.transform(test_features)

    # Create states (features + probabilities + mean prob)
    train_states = np.concatenate([
        train_features_scaled,
        train_probs,
        train_probs.mean(axis=1, keepdims=True)
    ], axis=1)

    test_states = np.concatenate([
        test_features_scaled,
        test_probs,
        test_probs.mean(axis=1, keepdims=True)
    ], axis=1)

    state_dim = train_states.shape[1]

    # Compute oracle actions (best model per sample)
    train_predictions = (train_probs > 0.5).astype(int)
    train_correct = (train_predictions == train_labels[:, np.newaxis]).astype(int)
    oracle_actions = train_correct.argmax(axis=1)

    # Compute logprob rewards
    baseline_prob = 0.5
    selected_probs = train_probs[np.arange(len(train_probs)), oracle_actions]
    rewards = np.log(selected_probs + 1e-8) - np.log(baseline_prob)

    # Create Q-network
    q_net = SimpleQNetwork(state_dim, n_models, hidden_dims=[128, 64]).to(device)
    optimizer = optim.Adam(q_net.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    # Training loop
    q_net.train()
    for epoch in range(epochs):
        # Convert to tensors
        states_t = torch.FloatTensor(train_states).to(device)
        actions_t = torch.LongTensor(oracle_actions).to(device)
        rewards_t = torch.FloatTensor(rewards).to(device)

        # Forward pass
        q_values = q_net(states_t)
        q_selected = q_values.gather(1, actions_t.unsqueeze(1)).squeeze(1)

        # Loss (no bootstrapping, gamma=0)
        loss = loss_fn(q_selected, rewards_t)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # Evaluation
    q_net.eval()
    with torch.no_grad():
        test_states_t = torch.FloatTensor(test_states).to(device)
        test_q_values = q_net(test_states_t).cpu().numpy()

    # DQN selects actions greedily
    dqn_actions = test_q_values.argmax(axis=1)

    # Compute accuracy
    dqn_predictions = (test_probs[np.arange(len(test_probs)), dqn_actions] > 0.5).astype(int)
    dqn_accuracy = (dqn_predictions == test_labels).mean()

    # Action distribution
    action_counts = np.bincount(dqn_actions, minlength=n_models)
    action_dist = action_counts / len(dqn_actions)

    # Oracle agreement
    test_predictions = (test_probs > 0.5).astype(int)
    test_correct = (test_predictions == test_labels[:, np.newaxis]).astype(int)
    test_oracle_actions = test_correct.argmax(axis=1)
    oracle_agreement = (dqn_actions == test_oracle_actions).mean()

    return {
        'dqn_accuracy': dqn_accuracy,
        'dqn_action_dist': action_dist,
        'oracle_agreement': oracle_agreement,
    }


def evaluate_window_config(
    obs_days: int,
    pred_days: int,
    sample_size: int,
    n_models: int = 5,
    device: str = 'cpu'
) -> Dict[str, any]:
    """
    Evaluate meta-learning on a single window configuration.

    Returns:
        Dictionary with all metrics
    """
    cache_path = generate_cache_path(obs_days, pred_days, sample_size)

    # Load cached data
    cached = _load_cached_samples(cache_path)
    if cached is None:
        return None

    sequences, features, labels, user_ids, course_ids = cached

    # We need baseline model probabilities
    # For simplicity, we'll use a quick RF/LR/GB ensemble
    # (In practice, you'd load pre-computed baseline predictions)
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.model_selection import train_test_split

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, stratify=labels, random_state=42
    )

    # Train baseline models
    models = {
        'lr': LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42),
        'rf': RandomForestClassifier(n_estimators=100, max_depth=10, class_weight='balanced',
                                     random_state=42, n_jobs=-1),
        'gb': GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3,
                                         random_state=42),
    }

    # Scale for LR
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train models and get probabilities
    train_probs = np.zeros((len(X_train), len(models)))
    test_probs = np.zeros((len(X_test), len(models)))
    baseline_accs = {}

    for i, (name, model) in enumerate(models.items()):
        if name == 'lr':
            model.fit(X_train_scaled, y_train)
            train_probs[:, i] = model.predict_proba(X_train_scaled)[:, 1]
            test_probs[:, i] = model.predict_proba(X_test_scaled)[:, 1]
            y_pred = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            train_probs[:, i] = model.predict_proba(X_train)[:, 1]
            test_probs[:, i] = model.predict_proba(X_test)[:, 1]
            y_pred = model.predict(X_test)

        baseline_accs[name] = (y_pred == y_test).mean()

    # Add calibrated RF
    calib_rf = CalibratedClassifierCV(
        RandomForestClassifier(n_estimators=100, max_depth=10, class_weight='balanced',
                              random_state=42, n_jobs=-1),
        method='isotonic',
        cv=3
    )
    calib_rf.fit(X_train, y_train)
    calib_train_prob = calib_rf.predict_proba(X_train)[:, 1]
    calib_test_prob = calib_rf.predict_proba(X_test)[:, 1]

    train_probs = np.column_stack([train_probs, calib_train_prob])
    test_probs = np.column_stack([test_probs, calib_test_prob])
    baseline_accs['calib_rf'] = (calib_rf.predict(X_test) == y_test).mean()

    # Add stacking ensemble
    stacking_train_prob = train_probs[:, :3].mean(axis=1)
    stacking_test_prob = test_probs[:, :3].mean(axis=1)
    train_probs = np.column_stack([train_probs, stacking_train_prob])
    test_probs = np.column_stack([test_probs, stacking_test_prob])
    stacking_pred = (stacking_test_prob > 0.5).astype(int)
    baseline_accs['stacking'] = (stacking_pred == y_test).mean()

    # Compute oracle performance on test set
    oracle_metrics = compute_oracle_performance(test_probs, y_test)

    # Train DQN
    dqn_metrics = train_simple_dqn(
        X_train, y_train, train_probs,
        X_test, y_test, test_probs,
        n_models=5,
        epochs=50,
        device=device
    )

    # Combine results
    results = {
        'obs_days': obs_days,
        'pred_days': pred_days,
        'dropout_rate': labels.mean(),
        'n_samples': len(labels),
        'best_baseline_acc': max(baseline_accs.values()),
        'best_baseline_name': max(baseline_accs, key=baseline_accs.get),
        **baseline_accs,
        **oracle_metrics,
        **dqn_metrics,
    }

    # Compute meta-learner gap
    results['oracle_gap'] = results['oracle_accuracy'] - results['best_baseline_acc']
    results['dqn_gap'] = results['dqn_accuracy'] - results['best_baseline_acc']
    results['dqn_to_oracle_gap'] = results['oracle_accuracy'] - results['dqn_accuracy']

    return results


def run_meta_ablation(
    windows: List[Tuple[int, int]],
    sample_size: int = 1000,
    device: str = 'cpu'
) -> pd.DataFrame:
    """
    Run meta-learning ablation across all window configurations.
    """
    print("=" * 80)
    print("Meta-Learning Window Ablation Study")
    print("=" * 80)
    print(f"Configurations: {len(windows)}")
    print(f"Sample size: {sample_size}")
    print("=" * 80)

    results_list = []

    for i, (obs_days, pred_days) in enumerate(windows, 1):
        print(f"\n[{i}/{len(windows)}] Evaluating obs={obs_days}d, pred={pred_days}d...")

        try:
            results = evaluate_window_config(obs_days, pred_days, sample_size, device=device)

            if results is None:
                print(f"  ✗ Cache not found, skipping")
                continue

            results_list.append(results)

            print(f"  ✓ Oracle: {results['oracle_accuracy']:.3f}, "
                  f"DQN: {results['dqn_accuracy']:.3f}, "
                  f"Best Baseline: {results['best_baseline_acc']:.3f} ({results['best_baseline_name']})")
            print(f"    Oracle gap: {results['oracle_gap']:.3f}, "
                  f"DQN gap: {results['dqn_gap']:.3f}")

        except Exception as e:
            print(f"  ✗ Error: {e}")
            import traceback
            traceback.print_exc()
            continue

    df = pd.DataFrame(results_list)
    return df


def print_results_summary(df: pd.DataFrame):
    """Print formatted results summary."""
    print("\n" + "=" * 80)
    print("META-LEARNING ABLATION RESULTS")
    print("=" * 80)

    # Sort by observation days, then prediction days
    df_sorted = df.sort_values(['obs_days', 'pred_days'])

    print("\n📊 Meta-Learner Gap Analysis:")
    print("\nOracle Gap (Oracle - Best Baseline):")
    pivot_oracle = df_sorted.pivot(index='obs_days', columns='pred_days', values='oracle_gap')
    print(pivot_oracle.to_string(float_format=lambda x: f'{x:.3f}'))

    print("\nDQN Gap (DQN - Best Baseline):")
    pivot_dqn = df_sorted.pivot(index='obs_days', columns='pred_days', values='dqn_gap')
    print(pivot_dqn.to_string(float_format=lambda x: f'{x:.3f}'))

    print("\nDQN-to-Oracle Gap (Oracle - DQN):")
    pivot_dqn_oracle = df_sorted.pivot(index='obs_days', columns='pred_days', values='dqn_to_oracle_gap')
    print(pivot_dqn_oracle.to_string(float_format=lambda x: f'{x:.3f}'))

    print("\n" + "=" * 80)
    print("KEY FINDINGS")
    print("=" * 80)

    # Best window for meta-learning
    best_oracle_gap_idx = df['oracle_gap'].idxmax()
    best_oracle_gap = df.iloc[best_oracle_gap_idx]
    print(f"\nBest Oracle Gap: obs={best_oracle_gap['obs_days']:.0f}d, pred={best_oracle_gap['pred_days']:.0f}d")
    print(f"  Oracle gap: {best_oracle_gap['oracle_gap']:.3f} "
          f"(Oracle: {best_oracle_gap['oracle_accuracy']:.3f}, "
          f"Best Baseline: {best_oracle_gap['best_baseline_acc']:.3f})")

    best_dqn_gap_idx = df['dqn_gap'].idxmax()
    best_dqn_gap = df.iloc[best_dqn_gap_idx]
    print(f"\nBest DQN Gap: obs={best_dqn_gap['obs_days']:.0f}d, pred={best_dqn_gap['pred_days']:.0f}d")
    print(f"  DQN gap: {best_dqn_gap['dqn_gap']:.3f} "
          f"(DQN: {best_dqn_gap['dqn_accuracy']:.3f}, "
          f"Best Baseline: {best_dqn_gap['best_baseline_acc']:.3f})")

    # Current (14, 14) performance
    current = df[(df['obs_days'] == 14) & (df['pred_days'] == 14)]
    if len(current) > 0:
        current = current.iloc[0]
        print(f"\nCurrent (14d, 14d) Configuration:")
        print(f"  Oracle gap: {current['oracle_gap']:.3f} "
              f"(Oracle: {current['oracle_accuracy']:.3f}, "
              f"Best Baseline: {current['best_baseline_acc']:.3f})")
        print(f"  DQN gap: {current['dqn_gap']:.3f} "
              f"(DQN: {current['dqn_accuracy']:.3f})")
        print(f"  DQN captures {(current['dqn_gap'] / current['oracle_gap'] * 100):.1f}% of oracle gap")

    # Average gaps by observation window
    print("\nAverage Gaps by Observation Window:")
    obs_summary = df.groupby('obs_days')[['oracle_gap', 'dqn_gap']].mean()
    print(obs_summary.to_string(float_format=lambda x: f'{x:.3f}'))

    # Average gaps by prediction window
    print("\nAverage Gaps by Prediction Window:")
    pred_summary = df.groupby('pred_days')[['oracle_gap', 'dqn_gap']].mean()
    print(pred_summary.to_string(float_format=lambda x: f'{x:.3f}'))


def save_results(df: pd.DataFrame, output_dir: str):
    """Save results to CSV."""
    os.makedirs(output_dir, exist_ok=True)

    csv_path = os.path.join(output_dir, "meta_window_ablation_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n💾 Saved results to: {csv_path}")

    # Create visualization if matplotlib available
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        fig.suptitle('Meta-Learning Performance by Window Configuration', fontsize=16)

        metrics = [
            ('oracle_gap', 'Oracle Gap\n(Oracle - Best Baseline)'),
            ('dqn_gap', 'DQN Gap\n(DQN - Best Baseline)'),
            ('dqn_to_oracle_gap', 'DQN-to-Oracle Gap\n(Oracle - DQN)')
        ]

        for ax, (metric, title) in zip(axes, metrics):
            pivot = df.pivot(index='obs_days', columns='pred_days', values=metric)

            # Determine color scale based on metric
            if metric == 'dqn_to_oracle_gap':
                cmap = 'RdYlGn_r'  # Red = high gap (bad), Green = low gap (good)
            else:
                cmap = 'RdYlGn'  # Red = low gap (bad), Green = high gap (good)

            sns.heatmap(
                pivot,
                annot=True,
                fmt='.3f',
                cmap=cmap,
                ax=ax,
                cbar_kws={'label': 'Gap'}
            )

            ax.set_title(title)
            ax.set_xlabel('Prediction Window (days)')
            ax.set_ylabel('Observation Window (days)')

        plt.tight_layout()

        fig_path = os.path.join(output_dir, "meta_window_ablation_heatmap.png")
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        print(f"📊 Saved heatmap to: {fig_path}")

        plt.close()

    except ImportError:
        print("⚠️  Matplotlib not available, skipping visualization")
    except Exception as e:
        print(f"⚠️  Could not create visualization: {e}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Meta-learning window ablation study"
    )
    parser.add_argument(
        '--sample-size',
        type=int,
        default=1000,
        help="Sample size per configuration (default: 1000)"
    )
    parser.add_argument(
        '--windows',
        type=str,
        nargs='+',
        help="Window configurations as 'obs,pred' (e.g., '7,14' '14,14' '28,7')"
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help="Output directory (default: results/meta_window_ablation/)"
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cpu',
        choices=['cpu', 'cuda', 'mps'],
        help="Device for PyTorch (default: cpu)"
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # Parse windows
    if args.windows:
        windows = []
        for w in args.windows:
            obs, pred = map(int, w.split(','))
            windows.append((obs, pred))
    else:
        windows = DEFAULT_WINDOWS

    # Set output directory
    if args.output_dir is None:
        results_dir = _default_results_dir()
        output_dir = os.path.join(results_dir, "meta_window_ablation")
    else:
        output_dir = args.output_dir

    # Run ablation
    df = run_meta_ablation(
        windows=windows,
        sample_size=args.sample_size,
        device=args.device
    )

    # Print results
    print_results_summary(df)

    # Save results
    save_results(df, output_dir)

    print("\n" + "=" * 80)
    print("✅ Meta-learning window ablation complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()

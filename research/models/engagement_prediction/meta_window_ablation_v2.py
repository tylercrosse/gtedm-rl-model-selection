#!/usr/bin/env python3
"""
Meta-Learning Window Ablation Study (Using Existing Infrastructure)
===================================================================

Evaluates meta-learning models across different window configurations
using your existing DQN, bandit, and probs-only implementations.

Usage:
    python -m research.models.engagement_prediction.meta_window_ablation_v2

    # Or test on subset
    python -m research.models.engagement_prediction.meta_window_ablation_v2 --windows 7,14 14,14 28,7
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

# Import your existing implementations
sys.path.insert(0, str(Path(__file__).parent))
import dqn_meta_v2


# Default window configurations
DEFAULT_WINDOWS = [
    (7, 7), (7, 14), (7, 21), (7, 28),
    (14, 7), (14, 14), (14, 21), (14, 28),
    (21, 7), (21, 14), (21, 21), (21, 28),
    (28, 7), (28, 14), (28, 21), (28, 28),
]


def _default_results_dir() -> str:
    """Get default results directory."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(script_dir))), "results"
    )


def generate_cache_path(obs_days: int, pred_days: int, sample_size: int) -> str:
    """Generate cache file path for given window configuration."""
    results_dir = _default_results_dir()
    filename = f"dropout_samples_obs{obs_days}_pred{pred_days}_{sample_size}.npz"
    return os.path.join(results_dir, filename)


def evaluate_window_config(
    obs_days: int,
    pred_days: int,
    sample_size: int,
    reward_type: str = 'logprob',
    epochs: int = 50
) -> Dict[str, any]:
    """
    Evaluate meta-learning on a single window configuration using existing infrastructure.

    Returns:
        Dictionary with all metrics
    """
    cache_path = generate_cache_path(obs_days, pred_days, sample_size)

    # Check if cache exists
    if not os.path.exists(cache_path):
        return None

    print(f"  Loading cache: {cache_path}")

    try:
        # Load data using existing function
        X, y, course_ids = dqn_meta_v2.load_cache(cache_path)

        # Split data
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )

        # Create scaler for state construction
        scaler = StandardScaler().fit(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Train baseline models using existing function
        print(f"  Training baseline models...")
        candidates = dqn_meta_v2.train_candidates(X_train, y_train)
        model_names = list(candidates.keys())

        # Extract baseline results
        baseline_accs = {}
        for name, model in candidates.items():
            y_pred = model.predict(X_test)
            baseline_accs[name] = (y_pred == y_test).mean()

        best_baseline_acc = max(baseline_accs.values())
        best_baseline_name = max(baseline_accs, key=baseline_accs.get)

        # Build buffer using existing function with CV
        print(f"  Building offline buffer with 4-fold CV...")
        buffer = dqn_meta_v2.build_buffer_cv(
            X_train, y_train,
            scaler=scaler,
            action_list=model_names,
            n_splits=4,
            reward_type=reward_type
        )

        # Compute oracle performance on test set
        # We need test probabilities from all models
        test_probs = []
        for name in model_names:
            probs = candidates[name].predict_proba(X_test)[:, 1]
            test_probs.append(probs)

        test_probs = np.column_stack(test_probs)

        # Compute oracle: best model per sample
        test_predictions = (test_probs > 0.5).astype(int)
        test_correct = (test_predictions == y_test[:, np.newaxis]).astype(int)
        oracle_actions = test_correct.argmax(axis=1)
        oracle_accuracy = test_correct.max(axis=1).mean()

        # Train DQN using existing function
        print(f"  Training DQN (reward={reward_type}, epochs={epochs})...")
        q_net, greedy_match, train_greedy_actions, train_q_vals = dqn_meta_v2.train_dqn(
            buffer,
            num_actions=len(candidates),
            epochs=epochs,
            batch_size=64
        )

        # Evaluate DQN on test set
        # Build test states using same pattern as in dqn_meta_v2.evaluate_dqn
        # State: [scaled features, model probabilities, mean_prob, dropout_risk_bin]
        mean_prob = test_probs.mean(axis=1, keepdims=True)  # (N, 1)

        # Bin into 3 categories: low (<0.33), mid (0.33-0.67), high (>0.67)
        dropout_risk_bin = np.zeros((len(mean_prob), 3))  # One-hot encoding
        low_risk = mean_prob.flatten() < 0.33
        high_risk = mean_prob.flatten() > 0.67
        mid_risk = ~low_risk & ~high_risk
        dropout_risk_bin[low_risk, 0] = 1
        dropout_risk_bin[mid_risk, 1] = 1
        dropout_risk_bin[high_risk, 2] = 1

        test_states = np.concatenate([X_test_scaled, test_probs, mean_prob, dropout_risk_bin], axis=1)

        # Get DQN actions
        with torch.no_grad():
            test_states_t = torch.FloatTensor(test_states)
            q_values = q_net(test_states_t).numpy()
        dqn_actions = q_values.argmax(axis=1)

        # Compute DQN accuracy
        dqn_predictions = (test_probs[np.arange(len(test_probs)), dqn_actions] > 0.5).astype(int)
        dqn_accuracy = (dqn_predictions == y_test).mean()

        # Oracle agreement
        oracle_agreement = (dqn_actions == oracle_actions).mean()

        # Action distributions
        action_counts = np.bincount(dqn_actions, minlength=len(candidates))
        dqn_action_dist = action_counts / len(dqn_actions)

        oracle_action_counts = np.bincount(oracle_actions, minlength=len(candidates))
        oracle_action_dist = oracle_action_counts / len(oracle_actions)

        # Compile results
        results = {
            'obs_days': obs_days,
            'pred_days': pred_days,
            'dropout_rate': y.mean(),
            'n_samples': len(y),
            'best_baseline_acc': best_baseline_acc,
            'best_baseline_name': best_baseline_name,
            **baseline_accs,
            'oracle_accuracy': oracle_accuracy,
            'dqn_accuracy': dqn_accuracy,
            'oracle_agreement': oracle_agreement,
            'oracle_gap': oracle_accuracy - best_baseline_acc,
            'dqn_gap': dqn_accuracy - best_baseline_acc,
            'dqn_to_oracle_gap': oracle_accuracy - dqn_accuracy,
        }

        # Add action distributions as separate columns
        for i, name in enumerate(model_names):
            results[f'oracle_action_{name}'] = oracle_action_dist[i]
            results[f'dqn_action_{name}'] = dqn_action_dist[i]

        return results

    except Exception as e:
        print(f"  ✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return None


def run_meta_ablation(
    windows: List[Tuple[int, int]],
    sample_size: int = 1000,
    reward_type: str = 'logprob',
    epochs: int = 50
) -> pd.DataFrame:
    """Run meta-learning ablation across all window configurations."""
    print("=" * 80)
    print("Meta-Learning Window Ablation Study")
    print("=" * 80)
    print(f"Configurations: {len(windows)}")
    print(f"Sample size: {sample_size}")
    print(f"Reward type: {reward_type}")
    print(f"DQN epochs: {epochs}")
    print("=" * 80)

    results_list = []

    for i, (obs_days, pred_days) in enumerate(windows, 1):
        print(f"\n[{i}/{len(windows)}] Evaluating obs={obs_days}d, pred={pred_days}d...")

        results = evaluate_window_config(
            obs_days, pred_days, sample_size,
            reward_type=reward_type, epochs=epochs
        )

        if results is None:
            print(f"  ✗ Skipped (cache not found or error)")
            continue

        results_list.append(results)

        print(f"  ✓ Oracle: {results['oracle_accuracy']:.3f}, "
              f"DQN: {results['dqn_accuracy']:.3f}, "
              f"Best Baseline: {results['best_baseline_acc']:.3f} ({results['best_baseline_name']})")
        print(f"    Oracle gap: {results['oracle_gap']:.3f}, "
              f"DQN gap: {results['dqn_gap']:.3f}, "
              f"Oracle agreement: {results['oracle_agreement']:.1%}")

    df = pd.DataFrame(results_list)
    return df


def print_results_summary(df: pd.DataFrame):
    """Print formatted results summary."""
    print("\n" + "=" * 80)
    print("META-LEARNING ABLATION RESULTS")
    print("=" * 80)

    # Sort by observation days, then prediction days
    df_sorted = df.sort_values(['obs_days', 'pred_days'])

    print("\n📊 Oracle Gap (Oracle - Best Baseline):")
    pivot_oracle = df_sorted.pivot(index='obs_days', columns='pred_days', values='oracle_gap')
    print(pivot_oracle.to_string(float_format=lambda x: f'{x:.3f}'))

    print("\n📊 DQN Gap (DQN - Best Baseline):")
    pivot_dqn = df_sorted.pivot(index='obs_days', columns='pred_days', values='dqn_gap')
    print(pivot_dqn.to_string(float_format=lambda x: f'{x:.3f}'))

    print("\n📊 Oracle Agreement:")
    pivot_agreement = df_sorted.pivot(index='obs_days', columns='pred_days', values='oracle_agreement')
    print(pivot_agreement.to_string(float_format=lambda x: f'{x:.1%}'))

    print("\n" + "=" * 80)
    print("KEY FINDINGS")
    print("=" * 80)

    # Best window for meta-learning
    best_oracle_gap_idx = df['oracle_gap'].idxmax()
    best_oracle_gap = df.iloc[best_oracle_gap_idx]
    print(f"\n🏆 Highest Oracle Gap: obs={best_oracle_gap['obs_days']:.0f}d, pred={best_oracle_gap['pred_days']:.0f}d")
    print(f"   Oracle: {best_oracle_gap['oracle_accuracy']:.3f}, "
          f"Best Baseline: {best_oracle_gap['best_baseline_acc']:.3f}, "
          f"Gap: {best_oracle_gap['oracle_gap']:.3f}")

    best_dqn_gap_idx = df['dqn_gap'].idxmax()
    best_dqn_gap = df.iloc[best_dqn_gap_idx]
    print(f"\n🏆 Highest DQN Gap: obs={best_dqn_gap['obs_days']:.0f}d, pred={best_dqn_gap['pred_days']:.0f}d")
    print(f"   DQN: {best_dqn_gap['dqn_accuracy']:.3f}, "
          f"Best Baseline: {best_dqn_gap['best_baseline_acc']:.3f}, "
          f"Gap: {best_dqn_gap['dqn_gap']:.3f}")

    # Current (14, 14) performance
    current = df[(df['obs_days'] == 14) & (df['pred_days'] == 14)]
    if len(current) > 0:
        current = current.iloc[0]
        print(f"\n📌 Current (14d, 14d) Configuration:")
        print(f"   Oracle gap: {current['oracle_gap']:.3f}, "
              f"DQN gap: {current['dqn_gap']:.3f}")
        if current['oracle_gap'] > 0:
            dqn_capture_pct = (current['dqn_gap'] / current['oracle_gap'] * 100)
            print(f"   DQN captures {dqn_capture_pct:.1f}% of oracle gap")

    # Average gaps by window dimension
    print("\n📊 Average Gaps by Observation Window:")
    obs_summary = df.groupby('obs_days')[['oracle_gap', 'dqn_gap', 'oracle_agreement']].mean()
    print(obs_summary.to_string(float_format=lambda x: f'{x:.3f}'))

    print("\n📊 Average Gaps by Prediction Window:")
    pred_summary = df.groupby('pred_days')[['oracle_gap', 'dqn_gap', 'oracle_agreement']].mean()
    print(pred_summary.to_string(float_format=lambda x: f'{x:.3f}'))


def save_results(df: pd.DataFrame, output_dir: str):
    """Save results to CSV and create visualizations."""
    os.makedirs(output_dir, exist_ok=True)

    csv_path = os.path.join(output_dir, "meta_window_ablation_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n💾 Saved results to: {csv_path}")

    # Create visualization
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        fig.suptitle('Meta-Learning Performance by Window Configuration', fontsize=16)

        metrics = [
            ('oracle_gap', 'Oracle Gap\n(Oracle - Best Baseline)'),
            ('dqn_gap', 'DQN Gap\n(DQN - Best Baseline)'),
            ('oracle_agreement', 'Oracle Agreement\n(DQN matches Oracle)')
        ]

        for ax, (metric, title) in zip(axes, metrics):
            pivot = df.pivot(index='obs_days', columns='pred_days', values=metric)

            if metric == 'oracle_agreement':
                cmap = 'RdYlGn'
                fmt = '.1%'
            else:
                cmap = 'RdYlGn'
                fmt = '.3f'

            sns.heatmap(
                pivot,
                annot=True,
                fmt=fmt,
                cmap=cmap,
                ax=ax,
                cbar_kws={'label': metric.replace('_', ' ').title()}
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
        description="Meta-learning window ablation using existing infrastructure"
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
        '--reward-type',
        type=str,
        default='logprob',
        choices=['logprob', 'clipped', 'margin', 'hybrid'],
        help="DQN reward type (default: logprob)"
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=50,
        help="DQN training epochs (default: 50)"
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help="Output directory (default: results/meta_window_ablation/)"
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
        reward_type=args.reward_type,
        epochs=args.epochs
    )

    if len(df) == 0:
        print("\n❌ No results collected. Check that cache files exist.")
        return

    # Print results
    print_results_summary(df)

    # Save results
    save_results(df, output_dir)

    print("\n" + "=" * 80)
    print("✅ Meta-learning window ablation complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Buffer Quality Analysis for Meta-Learning DQN.

Analyzes the offline RL buffer to understand:
1. Reward distribution across CV folds
2. Oracle action distribution
3. State-action consistency (do similar states have similar oracle actions?)

Usage:
    uv run -m research.models.engagement_prediction.analyze_buffer_quality --obs-days 14 --pred-days 14
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Import existing infrastructure
sys.path.insert(0, str(Path(__file__).parent))
import dqn_meta_v2


def analyze_buffer_quality(buffer, model_names):
    """Diagnose buffer reward distribution and action consistency."""
    # Extract from Buffer dataclass
    states = buffer.states
    actions = buffer.actions
    rewards = buffer.rewards

    print("\n" + "=" * 80)
    print("BUFFER QUALITY ANALYSIS")
    print("=" * 80)

    print(f"\n📦 Buffer Statistics:")
    print(f"   Buffer size: {len(states)}")
    print(f"   State dimension: {states.shape[1]}")
    print(f"   Number of actions: {len(model_names)}")

    print(f"\n📊 Reward Distribution:")
    print(f"   Mean:    {rewards.mean():>8.3f}")
    print(f"   Std:     {rewards.std():>8.3f}")
    print(f"   Min:     {rewards.min():>8.3f}")
    print(f"   Max:     {rewards.max():>8.3f}")
    print(f"   Q1:      {np.percentile(rewards, 25):>8.3f}")
    print(f"   Median:  {np.median(rewards):>8.3f}")
    print(f"   Q3:      {np.percentile(rewards, 75):>8.3f}")

    # Check for outliers
    q1 = np.percentile(rewards, 25)
    q3 = np.percentile(rewards, 75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    outliers = (rewards < lower_bound) | (rewards > upper_bound)

    print(f"\n   Outliers (IQR method):")
    print(f"      Count: {outliers.sum()} ({outliers.mean():.1%})")
    print(f"      Range: [{lower_bound:.3f}, {upper_bound:.3f}]")

    if outliers.sum() > 0:
        print(f"      Outlier rewards: min={rewards[outliers].min():.3f}, max={rewards[outliers].max():.3f}")

    # Reward distribution by quartile
    print(f"\n   Reward Quartile Analysis:")
    for i, q in enumerate([0, 25, 50, 75, 100]):
        val = np.percentile(rewards, q)
        count = (rewards <= val).sum() if q < 100 else len(rewards)
        print(f"      {q:>3}th percentile: {val:>8.3f} ({count:>4} samples)")

    print(f"\n📊 Oracle Action Distribution:")
    action_counts = []
    for i, name in enumerate(model_names):
        count = (actions == i).sum()
        pct = count / len(actions)
        action_counts.append((name, count, pct))
        print(f"   {name:12s}: {count:>4} ({pct:>6.1%})")

    # Compute entropy to measure action diversity
    action_probs = np.array([pct for _, _, pct in action_counts])
    action_probs = action_probs[action_probs > 0]  # Remove zeros for log
    entropy = -np.sum(action_probs * np.log2(action_probs))
    max_entropy = np.log2(len(model_names))
    normalized_entropy = entropy / max_entropy

    print(f"\n   Action Entropy:")
    print(f"      Raw:        {entropy:.3f} bits")
    print(f"      Max:        {max_entropy:.3f} bits")
    print(f"      Normalized: {normalized_entropy:.3f} (1.0 = uniform)")

    if normalized_entropy < 0.3:
        print(f"      ⚠️  Very low entropy! Oracle strongly prefers one action.")
    elif normalized_entropy < 0.6:
        print(f"      ⚡ Moderate entropy. Some action imbalance.")
    else:
        print(f"      ✅ High entropy. Diverse action distribution.")

    print(f"\n📊 State-Action Consistency Analysis:")
    print(f"   Checking if similar states have similar oracle actions...")

    # Use k-NN to find similar states
    k = min(11, len(states))  # 10 neighbors + self
    nbrs = NearestNeighbors(n_neighbors=k, metric='euclidean').fit(states)
    distances, indices = nbrs.kneighbors(states)

    action_consistency = []
    distance_to_neighbors = []

    for i in range(len(states)):
        neighbors = indices[i][1:]  # Exclude self
        neighbor_dists = distances[i][1:]

        # How many neighbors have same action?
        same_action = (actions[neighbors] == actions[i]).mean()
        action_consistency.append(same_action)
        distance_to_neighbors.append(neighbor_dists.mean())

    action_consistency = np.array(action_consistency)
    distance_to_neighbors = np.array(distance_to_neighbors)

    print(f"\n   Neighbor Agreement (k={k-1}):")
    print(f"      Mean:   {action_consistency.mean():>6.1%}")
    print(f"      Median: {np.median(action_consistency):>6.1%}")
    print(f"      Std:    {action_consistency.std():>6.3f}")
    print(f"      Min:    {action_consistency.min():>6.1%}")
    print(f"      Max:    {action_consistency.max():>6.1%}")

    # Interpret
    mean_consistency = action_consistency.mean()
    if mean_consistency < 0.3:
        print(f"      ⚠️  Very low consistency! Oracle is highly inconsistent.")
        print(f"          Similar states often have different oracle actions.")
        print(f"          This makes learning extremely difficult.")
    elif mean_consistency < 0.5:
        print(f"      ⚡ Moderate consistency. Learning will be challenging.")
    elif mean_consistency < 0.7:
        print(f"      ✅ Good consistency. Oracle shows learnable patterns.")
    else:
        print(f"      ✅ High consistency. Oracle is very predictable.")

    print(f"\n   Average Neighbor Distance:")
    print(f"      Mean:   {distance_to_neighbors.mean():.3f}")
    print(f"      Median: {np.median(distance_to_neighbors):.3f}")
    print(f"      Note: Higher distance means sparser state space")

    # Consistency by action
    print(f"\n   Consistency by Action:")
    for i, name in enumerate(model_names):
        mask = actions == i
        if mask.sum() > 0:
            avg_consistency = action_consistency[mask].mean()
            print(f"      {name:12s}: {avg_consistency:>6.1%} (from {mask.sum():>4} samples)")

    # Analyze relationship between reward and consistency
    print(f"\n📊 Reward vs. Consistency:")

    # Bin by consistency quartiles
    for q_low, q_high in [(0, 25), (25, 50), (50, 75), (75, 100)]:
        low = np.percentile(action_consistency, q_low)
        high = np.percentile(action_consistency, q_high)

        if q_high == 100:
            mask = (action_consistency >= low)
        else:
            mask = (action_consistency >= low) & (action_consistency < high)

        if mask.sum() > 0:
            avg_reward = rewards[mask].mean()
            std_reward = rewards[mask].std()
            print(f"   Consistency {q_low:>2}-{q_high:>3}%: "
                  f"reward = {avg_reward:>7.3f} ± {std_reward:.3f} (n={mask.sum():>4})")

    print("\n" + "=" * 80)
    print("KEY DIAGNOSTICS")
    print("=" * 80)

    # Diagnose potential issues
    issues = []

    if outliers.mean() > 0.1:
        issues.append(f"⚠️  HIGH REWARD NOISE: {outliers.mean():.1%} of rewards are outliers")

    if normalized_entropy < 0.3:
        issues.append(f"⚠️  SEVERE ACTION IMBALANCE: Entropy = {normalized_entropy:.3f}")

    if mean_consistency < 0.5:
        issues.append(f"⚠️  LOW STATE-ACTION CONSISTENCY: {mean_consistency:.1%} agreement")

    if len(issues) == 0:
        print("✅ No major issues detected in buffer quality.")
    else:
        print("Issues detected:")
        for issue in issues:
            print(f"   {issue}")

    print("\n" + "=" * 80)

    return {
        'reward_stats': {
            'mean': rewards.mean(),
            'std': rewards.std(),
            'min': rewards.min(),
            'max': rewards.max(),
            'outlier_pct': outliers.mean()
        },
        'action_dist': {name: (actions == i).mean()
                       for i, name in enumerate(model_names)},
        'action_entropy': normalized_entropy,
        'consistency': action_consistency.mean(),
        'consistency_std': action_consistency.std()
    }


def main():
    parser = argparse.ArgumentParser(description='Analyze buffer quality for meta-learning')
    parser.add_argument('--obs-days', type=int, default=14,
                       help='Observation window in days')
    parser.add_argument('--pred-days', type=int, default=14,
                       help='Prediction window in days')
    parser.add_argument('--sample-size', type=int, default=1000,
                       help='Sample size')
    parser.add_argument('--reward-type', type=str, default='clipped',
                       choices=['logprob', 'clipped', 'margin', 'hybrid', 'oracle_match'],
                       help='Reward type')

    args = parser.parse_args()

    print(f"Analyzing buffer quality for ({args.obs_days}d, {args.pred_days}d) configuration")
    print(f"Reward type: {args.reward_type}")

    # Load cached data
    cache_path = (
        f"results/dropout_samples_"
        f"obs{args.obs_days}_pred{args.pred_days}_{args.sample_size}.npz"
    )

    print(f"Loading data from {cache_path}...")
    X, y, course_ids = dqn_meta_v2.load_cache(cache_path)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Create scaler
    scaler = StandardScaler().fit(X_train)

    # Train baseline models
    print(f"Training baseline models...")
    candidates = dqn_meta_v2.train_candidates(X_train, y_train)
    model_names = list(candidates.keys())

    # Build buffer with 4-fold CV
    print(f"Building buffer with 4-fold CV (reward={args.reward_type})...")
    buffer = dqn_meta_v2.build_buffer_cv(
        X_train, y_train,
        scaler=scaler,
        action_list=model_names,
        n_splits=4,
        reward_type=args.reward_type
    )

    # Analyze buffer
    analysis = analyze_buffer_quality(buffer, model_names)

    print(f"\n✅ Analysis complete!")

    return analysis


if __name__ == "__main__":
    main()

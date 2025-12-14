"""
Enhanced version of meta_policy_bandit.py with oracle agreement diagnostics.

Run:
    uv run -m research.models.engagement_prediction.meta_policy_bandit_diagnostic \
        --cache-path results/dropout_samples_obs14_pred14_1000.npz
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.metrics import accuracy_score

# Import existing bandit implementation
sys.path.insert(0, str(Path(__file__).parent))
import meta_policy_bandit


def compute_oracle_agreement(
    meta_model,
    models: Dict[str, object],
    X_state: np.ndarray,
    X_raw: np.ndarray,
    y: np.ndarray,
    action_list: List[str],
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Compute oracle agreement and action distributions.

    Returns:
        bandit_actions: Actions chosen by bandit
        oracle_actions: Optimal actions (oracle)
        oracle_agreement: Fraction of samples where bandit matches oracle
        oracle_acc: Oracle accuracy (best model per sample)
    """
    device = next(meta_model.parameters()).device

    # Get bandit actions
    with torch.no_grad():
        logits = meta_model(torch.from_numpy(X_state).float().to(device))
        bandit_actions = logits.argmax(dim=1).cpu().numpy()

    # Compute oracle actions (best model per sample)
    test_probs = []
    for name in action_list:
        probs = models[name].predict_proba(X_raw)[:, 1]
        test_probs.append(probs)
    test_probs = np.stack(test_probs, axis=1)

    # Oracle: select model with highest correctness
    test_predictions = (test_probs > 0.5).astype(int)
    test_correct = (test_predictions == y[:, np.newaxis]).astype(int)
    oracle_actions = test_correct.argmax(axis=1)
    oracle_acc = test_correct.max(axis=1).mean()

    # Compute agreement
    oracle_agreement = (bandit_actions == oracle_actions).mean()

    return bandit_actions, oracle_actions, oracle_agreement, oracle_acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-path", type=str,
                       default="results/dropout_samples_obs14_pred14_1000.npz")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--folds", type=int, default=4)
    args = parser.parse_args()

    if not os.path.exists(args.cache_path):
        raise SystemExit(f"❌ Cache not found: {args.cache_path}")

    print(f"📦 Loading cache: {args.cache_path}")
    X_raw, y, courses = meta_policy_bandit.load_cache(args.cache_path)

    if courses is not None:
        modes = np.array([meta_policy_bandit._is_online(c) for c in courses]).reshape(-1, 1)
        X = np.concatenate([X_raw, modes], axis=1)
    else:
        X = X_raw

    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    scaler = StandardScaler().fit(X_train_full)
    X_test_scaled = scaler.transform(X_test)

    print("🤖 Training candidate models (LR, RF, GB, calib RF, stacking)...")
    models = meta_policy_bandit.train_candidates(X_train_full, y_train_full)

    baseline_accs = {}
    for name, model in models.items():
        pred = model.predict(X_test)
        acc = accuracy_score(y_test, pred)
        baseline_accs[name] = acc
        print(f"  • {name} (test acc): {acc:.3f}")

    best_baseline_acc = max(baseline_accs.values())
    best_baseline_name = max(baseline_accs, key=baseline_accs.get)

    # Build buffer
    print("🏷️  Building action labels from best model per sample (CV folds)...")
    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42)
    buffer_states: List[np.ndarray] = []
    buffer_soft: List[np.ndarray] = []
    action_list = list(models.keys())

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train_full, y_train_full), start=1):
        X_tr, X_val = X_train_full[train_idx], X_train_full[val_idx]
        y_tr, y_val = y_train_full[train_idx], y_train_full[val_idx]
        fold_models = meta_policy_bandit.train_candidates(X_tr, y_tr)
        _, _, probs, soft_targets = meta_policy_bandit.build_labels(fold_models, X_val, y_val)
        X_val_scaled = scaler.transform(X_val)
        state = np.concatenate([X_val_scaled, probs], axis=1)
        buffer_states.append(state)
        buffer_soft.append(soft_targets)
        print(f"  Fold {fold}: collected {len(y_val)} samples for buffer")

    X_buffer = np.concatenate(buffer_states, axis=0)
    y_soft = np.concatenate(buffer_soft, axis=0)
    print(f"Buffer size: {X_buffer.shape[0]} samples")

    print("🏋️ Training meta-policy (contextual bandit)...")
    meta_model = meta_policy_bandit.train_meta_policy(
        X_buffer,
        y_soft,
        num_actions=len(action_list),
        epochs=args.epochs,
        weight_decay=1e-4,
        dropout=0.2,
    )

    # Evaluate on test
    test_probs = []
    for name in action_list:
        test_probs.append(models[name].predict_proba(X_test)[:, 1])
    test_probs = np.stack(test_probs, axis=1)
    X_test_state = np.concatenate([X_test_scaled, test_probs], axis=1)

    # Compute diagnostics
    bandit_actions, oracle_actions, oracle_agreement, oracle_acc = compute_oracle_agreement(
        meta_model, models, X_test_state, X_test, y_test, action_list
    )

    # Compute bandit accuracy
    bandit_preds = []
    for idx, act in enumerate(bandit_actions):
        model_name = action_list[act]
        proba = models[model_name].predict_proba(X_test[idx:idx+1])[:, 1]
        pred = (proba >= 0.5).astype(int)[0]
        bandit_preds.append(pred)
    bandit_preds = np.array(bandit_preds)
    bandit_acc = accuracy_score(y_test, bandit_preds)

    # Action distributions
    print("\n" + "=" * 80)
    print("BEHAVIORAL CLONING (BANDIT) DIAGNOSTICS")
    print("=" * 80)

    print(f"\n📊 Accuracy Comparison:")
    print(f"   Best baseline ({best_baseline_name}): {best_baseline_acc:.3f}")
    print(f"   Oracle (best per sample):             {oracle_acc:.3f}")
    print(f"   Bandit (supervised learning):         {bandit_acc:.3f}")

    print(f"\n📊 Gaps:")
    oracle_gap = oracle_acc - best_baseline_acc
    bandit_gap = bandit_acc - best_baseline_acc
    print(f"   Oracle gap:  {oracle_gap:+.3f} ({oracle_gap/oracle_gap*100:.1f}% of oracle)")
    print(f"   Bandit gap:  {bandit_gap:+.3f} ({bandit_gap/oracle_gap*100:.1f}% of oracle)")

    print(f"\n🤝 Oracle Agreement: {oracle_agreement:.1%}")
    print(f"   (Fraction of samples where bandit matches oracle action)")

    print(f"\n📊 Action Distribution Comparison:")
    print(f"   {'Model':<12s} {'Oracle':<10s} {'Bandit':<10s} {'Diff':<10s}")
    print(f"   {'-'*12} {'-'*10} {'-'*10} {'-'*10}")
    for i, name in enumerate(action_list):
        oracle_pct = (oracle_actions == i).mean()
        bandit_pct = (bandit_actions == i).mean()
        diff = abs(oracle_pct - bandit_pct)
        print(f"   {name:<12s} {oracle_pct:>8.1%}   {bandit_pct:>8.1%}   {diff:>8.1%}")

    print("\n" + "=" * 80)
    print("KEY INSIGHTS")
    print("=" * 80)

    if oracle_agreement >= 0.6:
        print("✅ HIGH AGREEMENT (≥60%): Problem IS learnable via supervised learning")
        print("   → State representation sufficient")
        print("   → DQN failure likely due to reward signal / RL algorithm issues")
        print("   → Try: Ensemble DQN, CQL, or better reward engineering")
    elif oracle_agreement >= 0.5:
        print("⚡ MODERATE AGREEMENT (50-60%): Partially learnable")
        print("   → State representation provides some signal but incomplete")
        print("   → Try: Add richer features (model disagreement, confidence)")
        print("   → Both supervised and RL approaches struggle")
    elif oracle_agreement >= 0.4:
        print("⚠️  LOW AGREEMENT (40-50%): Challenging but above random")
        print("   → Similar to k-NN consistency (39.1%)")
        print("   → State representation inadequate for current features")
        print("   → CRITICAL: Need feature enrichment before any approach works")
    else:
        print("❌ VERY LOW AGREEMENT (<40%): Problem not learnable from current state")
        print("   → State representation fundamentally insufficient")
        print("   → Must add richer features before trying any meta-learning")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()

"""
Improved offline DQN for dynamic model selection with:
1. Multiple reward shaping strategies (logprob, clipped correctness, oracle matching, margin)
2. Comprehensive action logging and analysis
3. Q-value distribution monitoring
4. Dropout-risk bin feature in state (helps DQN learn when to pick LR vs GB)

State representation: [22-23 features, 5 model probs, mean_prob, 3 risk bins] = 31-32 dim

Run with different reward types:
    # Original log-probability reward
    uv run -m research.models.engagement_prediction.dqn_meta_v2 \
        --cache-path results/dropout_samples_obs14_pred14_1000.npz \
        --reward-type logprob

    # Clipped correctness reward (recommended)
    uv run -m research.models.engagement_prediction.dqn_meta_v2 \
        --cache-path results/dropout_samples_obs14_pred14_1000.npz \
        --reward-type clipped

    # Oracle action matching with correctness bonus
    uv run -m research.models.engagement_prediction.dqn_meta_v2 \
        --cache-path results/dropout_samples_obs14_pred14_1000.npz \
        --reward-type oracle_match

    # Probability margin reward
    uv run -m research.models.engagement_prediction.dqn_meta_v2 \
        --cache-path results/dropout_samples_obs14_pred14_1000.npz \
        --reward-type margin
"""

from __future__ import annotations

import argparse
import os
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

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


@dataclass
class Buffer:
    states: np.ndarray  # (N, d) scaled
    actions: np.ndarray  # (N,) oracle actions
    rewards: np.ndarray  # (N,) rewards for oracle actions
    all_probs: np.ndarray  # (N, A) all model probabilities
    all_preds: np.ndarray  # (N, A) all model predictions
    labels: np.ndarray  # (N,) true labels


def load_cache(cache_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = np.load(cache_path, allow_pickle=True)
    courses = data["course_ids"] if "course_ids" in data else None
    return data["features"], data["labels"], courses


def _is_online(course_id: str) -> int:
    try:
        parts = str(course_id).split("+")
        if len(parts) >= 2 and "x" in parts[1].lower():
            return 1
    except Exception:
        pass
    return 0


def train_candidates(X_train, y_train):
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
    rf = RandomForestClassifier(**RF_KWARGS)
    gb = GradientBoostingClassifier(**GB_KWARGS)
    calib_rf = CalibratedClassifierCV(
        RandomForestClassifier(**RF_KWARGS),
        method="isotonic",
        cv=3,
        n_jobs=-1,
    )

    stacking = StackingClassifier(
        estimators=[("lr", lr), ("rf", rf), ("gb", gb)],
        final_estimator=LogisticRegression(max_iter=1000, random_state=42),
        stack_method="predict_proba",
        cv=3,
        n_jobs=-1,
    )

    models = {
        "lr": lr,
        "rf": rf,
        "gb": gb,
        "calib_rf": calib_rf,
        "stacking": stacking,
    }

    for name, model in models.items():
        model.fit(X_train, y_train)
    return models


def compute_rewards(
    probs: np.ndarray,
    preds: np.ndarray,
    y_valid: np.ndarray,
    best_action: np.ndarray,
    reward_type: str = "logprob",
    baseline_idx: int = 0,
) -> np.ndarray:
    """
    Compute rewards for the oracle actions using different strategies.

    Args:
        probs: (N, A) model probabilities
        preds: (N, A) model predictions
        y_valid: (N,) true labels
        best_action: (N,) oracle actions (best model per sample)
        reward_type: one of ['logprob', 'clipped', 'oracle_match', 'margin', 'hybrid']
        baseline_idx: index of baseline model (default: 0 = LR)

    Returns:
        rewards: (N,) rewards for the oracle actions
    """
    N = len(y_valid)

    if reward_type == "logprob":
        # Original: log-probability lift over baseline
        baseline_probs = probs[:, baseline_idx]
        baseline_logp = np.where(
            y_valid == 1, np.log(baseline_probs + 1e-8), np.log(1 - baseline_probs + 1e-8)
        )
        chosen_probs = probs[np.arange(N), best_action]
        chosen_logp = np.where(
            y_valid == 1, np.log(chosen_probs + 1e-8), np.log(1 - chosen_probs + 1e-8)
        )
        rewards = chosen_logp - baseline_logp

    elif reward_type == "clipped":
        # Clipped correctness: +1 if correct, -1 if wrong, relative to baseline
        chosen_preds = preds[np.arange(N), best_action]
        baseline_preds = preds[:, baseline_idx]

        chosen_correct = (chosen_preds == y_valid).astype(float)
        baseline_correct = (baseline_preds == y_valid).astype(float)

        # Map to {-1, +1}
        chosen_reward = 2 * chosen_correct - 1
        baseline_reward = 2 * baseline_correct - 1

        rewards = chosen_reward - baseline_reward  # Range: [-2, +2]

    elif reward_type == "oracle_match":
        # This is a bit circular since we're rewarding the oracle action
        # But we can use it with action matching bonus in training
        # For now, just use correctness
        chosen_preds = preds[np.arange(N), best_action]
        rewards = (chosen_preds == y_valid).astype(float)  # Range: [0, 1]

    elif reward_type == "margin":
        # Reward based on probability margin between chosen and runner-up
        chosen_probs = probs[np.arange(N), best_action]

        # Get runner-up probability (second best)
        probs_for_true = np.where(y_valid[:, None] == 1, probs, 1 - probs)
        sorted_probs = np.sort(probs_for_true, axis=1)
        runner_up_prob = sorted_probs[:, -2]  # Second highest

        margin = chosen_probs - runner_up_prob

        # Scale by correctness
        chosen_preds = preds[np.arange(N), best_action]
        correct = (chosen_preds == y_valid).astype(float)
        rewards = margin * (2 * correct - 1)  # Positive margin if correct, negative if wrong

    elif reward_type == "hybrid":
        # Hybrid: Combine correctness, margin, and implicit oracle matching
        # Since we're training on oracle actions, the "oracle matching" is implicit
        chosen_preds = preds[np.arange(N), best_action]
        chosen_probs = probs[np.arange(N), best_action]

        # Correctness component: strong signal
        correct = (chosen_preds == y_valid).astype(float)
        correctness_reward = 2 * correct - 1  # {-1, +1}

        # Margin component: encourages confident predictions
        probs_for_true = np.where(y_valid[:, None] == 1, probs, 1 - probs)
        sorted_probs = np.sort(probs_for_true, axis=1)
        runner_up_prob = sorted_probs[:, -2]
        margin = chosen_probs - runner_up_prob
        margin_bonus = 0.5 * margin  # Scale down to not dominate

        # Combined reward
        rewards = correctness_reward + margin_bonus

    else:
        raise ValueError(f"Unknown reward_type: {reward_type}")

    return rewards


def build_buffer(
    models: Dict,
    X_valid: np.ndarray,
    X_valid_scaled: np.ndarray,
    y_valid: np.ndarray,
    reward_type: str = "logprob",
) -> Buffer:
    """Build buffer with oracle actions and configurable rewards."""
    action_list = list(models.keys())
    num_actions = len(action_list)

    # Collect per-model predictions
    probs = []
    preds = []
    for name in action_list:
        proba = models[name].predict_proba(X_valid)[:, 1]
        pred = (proba >= 0.5).astype(int)
        probs.append(proba)
        preds.append(pred)

    probs = np.stack(probs, axis=1)  # (N, A)
    preds = np.stack(preds, axis=1)  # (N, A)

    # Oracle action: argmax over prob of true label
    true_label = y_valid.reshape(-1, 1)
    label_mat = np.where(true_label == 1, probs, 1.0 - probs)
    best_action = label_mat.argmax(axis=1)

    # Compute rewards
    baseline_idx = action_list.index("lr")
    rewards = compute_rewards(probs, preds, y_valid, best_action, reward_type, baseline_idx)

    # Add dropout-risk bin feature
    # Mean probability across models indicates overall dropout risk
    mean_prob = probs.mean(axis=1, keepdims=True)  # (N, 1)

    # Bin into 3 categories: low (<0.33), mid (0.33-0.67), high (>0.67)
    dropout_risk_bin = np.zeros((len(mean_prob), 3))  # One-hot encoding
    low_risk = mean_prob.flatten() < 0.33
    high_risk = mean_prob.flatten() > 0.67
    mid_risk = ~low_risk & ~high_risk
    dropout_risk_bin[low_risk, 0] = 1
    dropout_risk_bin[mid_risk, 1] = 1
    dropout_risk_bin[high_risk, 2] = 1

    # State: [scaled features, model probabilities, mean_prob, dropout_risk_bin]
    # Original: 22-23 features + 5 probs = 27-28 dim
    # New: 22-23 features + 5 probs + 1 mean_prob + 3 risk_bins = 31-32 dim
    states = np.concatenate([X_valid_scaled, probs, mean_prob, dropout_risk_bin], axis=1)

    return Buffer(
        states=states,
        actions=best_action,
        rewards=rewards,
        all_probs=probs,
        all_preds=preds,
        labels=y_valid,
    )


def build_buffer_cv(
    X: np.ndarray,
    y: np.ndarray,
    scaler: StandardScaler,
    action_list: List[str],
    n_splits: int = 4,
    reward_type: str = "logprob",
) -> Buffer:
    """Build a larger buffer via CV folds on the training set."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    buffer_states: List[np.ndarray] = []
    buffer_actions: List[np.ndarray] = []
    buffer_rewards: List[np.ndarray] = []
    buffer_probs: List[np.ndarray] = []
    buffer_preds: List[np.ndarray] = []
    buffer_labels: List[np.ndarray] = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        fold_models = train_candidates(X_tr, y_tr)
        X_val_scaled = scaler.transform(X_val)
        buf = build_buffer(fold_models, X_val, X_val_scaled, y_val, reward_type=reward_type)

        buffer_states.append(buf.states)
        buffer_actions.append(buf.actions)
        buffer_rewards.append(buf.rewards)
        buffer_probs.append(buf.all_probs)
        buffer_preds.append(buf.all_preds)
        buffer_labels.append(buf.labels)

        print(
            f"  Fold {fold}: {len(y_val)} samples | "
            f"reward mean={buf.rewards.mean():.3f} std={buf.rewards.std():.3f} | "
            f"range=[{buf.rewards.min():.3f}, {buf.rewards.max():.3f}]"
        )

    return Buffer(
        states=np.concatenate(buffer_states, axis=0),
        actions=np.concatenate(buffer_actions, axis=0),
        rewards=np.concatenate(buffer_rewards, axis=0),
        all_probs=np.concatenate(buffer_probs, axis=0),
        all_preds=np.concatenate(buffer_preds, axis=0),
        labels=np.concatenate(buffer_labels, axis=0),
    )


class QNet(nn.Module):
    def __init__(self, input_dim: int, num_actions: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_actions),
        )

    def forward(self, x):
        return self.net(x)


def train_dqn(buffer: Buffer, num_actions: int, epochs: int = 50, batch_size: int = 64):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = QNet(buffer.states.shape[1], num_actions).to(device)
    target = QNet(buffer.states.shape[1], num_actions).to(device)
    target.load_state_dict(model.state_dict())

    dataset = TensorDataset(
        torch.from_numpy(buffer.states).float(),
        torch.from_numpy(buffer.actions).long(),
        torch.from_numpy(buffer.rewards).float(),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    mse = nn.MSELoss()
    gamma = 0.0  # offline single-step; no bootstrapping for simplicity

    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for states, actions, rewards in loader:
            states = states.to(device)
            actions = actions.to(device)
            rewards = rewards.to(device)

            q_values = model(states)
            q_sa = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

            with torch.no_grad():
                target_q = rewards  # single-step reward

            loss = mse(q_sa, target_q)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item() * states.size(0)

        # Soft update target
        tau = 0.05
        with torch.no_grad():
            for tp, p in zip(target.parameters(), model.parameters()):
                tp.data.copy_(tau * p.data + (1 - tau) * tp.data)

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:03d} | loss={total_loss/len(dataset):.4f}")

    # Evaluate greedy policy on buffer
    model.eval()
    with torch.no_grad():
        states = torch.from_numpy(buffer.states).float().to(device)
        q_vals = model(states)
        greedy_actions = q_vals.argmax(dim=1).cpu().numpy()
        greedy_match = (greedy_actions == buffer.actions).mean()

    return model, greedy_match, greedy_actions, q_vals.cpu().numpy()


def analyze_q_values(q_vals: np.ndarray, action_list: List[str]):
    """Analyze Q-value distributions to understand DQN behavior."""
    print("\n" + "="*70)
    print("Q-VALUE ANALYSIS")
    print("="*70)

    # Mean Q-value per action
    print("\nMean Q-value per action:")
    for idx, name in enumerate(action_list):
        mean_q = q_vals[:, idx].mean()
        std_q = q_vals[:, idx].std()
        print(f"  {name:12s}: mean={mean_q:6.3f}, std={std_q:5.3f}")

    # Q-value range
    print(f"\nQ-value range: [{q_vals.min():.3f}, {q_vals.max():.3f}]")

    # How often is each action the greedy choice?
    greedy_actions = q_vals.argmax(axis=1)
    action_counts = Counter(greedy_actions)
    print("\nGreedy action distribution:")
    for idx, name in enumerate(action_list):
        count = action_counts.get(idx, 0)
        pct = 100.0 * count / len(q_vals)
        print(f"  {name:12s}: {count:4d} ({pct:5.1f}%)")

    # Q-value spread (max - min per sample)
    q_spread = q_vals.max(axis=1) - q_vals.min(axis=1)
    print(f"\nQ-value spread (max-min per sample): mean={q_spread.mean():.3f}, median={np.median(q_spread):.3f}")


def analyze_test_actions(
    test_actions: np.ndarray,
    oracle_actions: np.ndarray,
    test_preds: np.ndarray,
    y_test: np.ndarray,
    action_list: List[str],
):
    """Analyze test action distribution and performance."""
    print("\n" + "="*70)
    print("TEST ACTION ANALYSIS")
    print("="*70)

    # Action distribution
    print("\nDQN action distribution on test set:")
    action_counts = Counter(test_actions)
    for idx, name in enumerate(action_list):
        count = action_counts.get(idx, 0)
        pct = 100.0 * count / len(test_actions)
        print(f"  {name:12s}: {count:4d} ({pct:5.1f}%)")

    # Oracle action distribution (for comparison)
    print("\nOracle action distribution on test set:")
    oracle_counts = Counter(oracle_actions)
    for idx, name in enumerate(action_list):
        count = oracle_counts.get(idx, 0)
        pct = 100.0 * count / len(oracle_actions)
        print(f"  {name:12s}: {count:4d} ({pct:5.1f}%)")

    # Agreement with oracle
    agreement = (test_actions == oracle_actions).mean()
    print(f"\nDQN-Oracle agreement: {agreement:.3f}")

    # Performance conditioned on DQN action
    print("\nAccuracy when DQN selects each model:")
    for idx, name in enumerate(action_list):
        mask = test_actions == idx
        if mask.sum() == 0:
            print(f"  {name:12s}: (never selected)")
            continue
        acc = accuracy_score(y_test[mask], test_preds[mask])
        n = mask.sum()
        print(f"  {name:12s}: {acc:.3f} (n={n})")

    # Performance conditioned on oracle action
    print("\nAccuracy when Oracle selects each model:")
    for idx, name in enumerate(action_list):
        mask = oracle_actions == idx
        if mask.sum() == 0:
            continue
        # For oracle, we need to compute what the accuracy would be
        # Just report the subset
        n = mask.sum()
        dropout_rate = y_test[mask].mean()
        print(f"  {name:12s}: n={n:3d}, dropout_rate={dropout_rate:.3f}")


def evaluate_dqn(
    dqn_model: QNet,
    models: Dict[str, object],
    X_test: np.ndarray,
    X_test_scaled: np.ndarray,
    y_test: np.ndarray,
    action_list: List[str],
) -> Tuple[float, float, float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate DQN on test set.
    Returns: (accuracy, auc, f1, test_actions, test_preds, test_probs_all)
    """
    device = next(dqn_model.parameters()).device

    # Get model probabilities on test set
    test_probs = []
    for name in action_list:
        test_probs.append(models[name].predict_proba(X_test)[:, 1])
    test_probs = np.stack(test_probs, axis=1)

    # Add dropout-risk bin features (same as in build_buffer)
    mean_prob = test_probs.mean(axis=1, keepdims=True)  # (N, 1)

    # Bin into 3 categories: low (<0.33), mid (0.33-0.67), high (>0.67)
    dropout_risk_bin = np.zeros((len(mean_prob), 3))  # One-hot encoding
    low_risk = mean_prob.flatten() < 0.33
    high_risk = mean_prob.flatten() > 0.67
    mid_risk = ~low_risk & ~high_risk
    dropout_risk_bin[low_risk, 0] = 1
    dropout_risk_bin[mid_risk, 1] = 1
    dropout_risk_bin[high_risk, 2] = 1

    # Build test states: [scaled features, model probabilities, mean_prob, dropout_risk_bin]
    test_states = np.concatenate([X_test_scaled, test_probs, mean_prob, dropout_risk_bin], axis=1)

    # Get DQN actions
    with torch.no_grad():
        q_vals = dqn_model(torch.from_numpy(test_states).float().to(device))
        test_actions = q_vals.argmax(dim=1).cpu().numpy()

    # Get predictions from selected models
    test_preds = []
    test_chosen_probs = []
    for idx, act in enumerate(test_actions):
        model_name = action_list[act]
        proba = models[model_name].predict_proba(X_test[idx : idx + 1])[:, 1][0]
        pred = int(proba >= 0.5)
        test_preds.append(pred)
        test_chosen_probs.append(proba)

    test_preds = np.array(test_preds)
    test_chosen_probs = np.array(test_chosen_probs)

    acc = accuracy_score(y_test, test_preds)
    auc = roc_auc_score(y_test, test_chosen_probs)
    f1 = f1_score(y_test, test_preds)

    return acc, auc, f1, test_actions, test_preds, test_probs


def _parse_args():
    ap = argparse.ArgumentParser(description="Improved offline DQN for dropout model selection")
    ap.add_argument(
        "--cache-path",
        type=str,
        default="results/dropout_samples_obs14_pred14_1000.npz",
        help="Path to cached dropout samples (.npz)",
    )
    ap.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="DQN training epochs (default: 50)",
    )
    ap.add_argument(
        "--folds",
        type=int,
        default=4,
        help="Number of CV folds for buffer construction (default: 4)",
    )
    ap.add_argument(
        "--reward-type",
        type=str,
        default="logprob",
        choices=["logprob", "clipped", "oracle_match", "margin", "hybrid"],
        help="Reward shaping strategy (default: logprob)",
    )
    return ap.parse_args()


def main():
    args = _parse_args()
    if not os.path.exists(args.cache_path):
        raise SystemExit(f"❌ Cache not found: {args.cache_path}")

    print(f"📦 Loading cache: {args.cache_path}")
    print(f"🎯 Reward type: {args.reward_type}")

    X_raw, y, courses = load_cache(args.cache_path)
    if courses is not None:
        modes = np.array([_is_online(c) for c in courses]).reshape(-1, 1)
        X = np.concatenate([X_raw, modes], axis=1)
    else:
        X = X_raw

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    scaler = StandardScaler().fit(X_train_full)
    X_train_scaled = scaler.transform(X_train_full)
    X_test_scaled = scaler.transform(X_test)

    print("\n🤖 Training candidate models (LR, RF, GB, calib_rf, stacking)...")
    models = train_candidates(X_train_full, y_train_full)
    action_list = list(models.keys())

    # Baseline performance
    print("\n📊 Baseline model performance on test set:")
    for name in action_list:
        pred = models[name].predict(X_test)
        proba = models[name].predict_proba(X_test)[:, 1]
        acc = accuracy_score(y_test, pred)
        auc = roc_auc_score(y_test, proba)
        f1 = f1_score(y_test, pred)
        print(f"  • {name:12s} | acc={acc:.3f} | auc={auc:.3f} | f1={f1:.3f}")

    print(f"\n📦 Building offline buffer via CV (reward_type={args.reward_type})...")
    buffer = build_buffer_cv(
        X_train_full,
        y_train_full,
        scaler=scaler,
        action_list=action_list,
        n_splits=args.folds,
        reward_type=args.reward_type,
    )
    print(
        f"\nBuffer summary: {buffer.states.shape[0]} samples, "
        f"reward mean={buffer.rewards.mean():.4f}, std={buffer.rewards.std():.4f}"
    )

    print("\n🏋️ Training DQN on buffer...")
    dqn_model, greedy_match, train_greedy_actions, train_q_vals = train_dqn(
        buffer, num_actions=len(models), epochs=args.epochs
    )
    print(f"\n✅ DQN trained. Greedy action match to oracle (on train buffer): {greedy_match:.3f}")

    # Analyze Q-values on training buffer
    analyze_q_values(train_q_vals, action_list)

    # Evaluate on test set
    print("\n🎯 Evaluating DQN on held-out test set...")
    test_acc, test_auc, test_f1, test_actions, test_preds, test_probs = evaluate_dqn(
        dqn_model, models, X_test, X_test_scaled, y_test, action_list
    )

    print(f"\n{'='*70}")
    print(f"DQN TEST PERFORMANCE (reward_type={args.reward_type})")
    print(f"{'='*70}")
    print(f"Accuracy: {test_acc:.3f}")
    print(f"AUC:      {test_auc:.3f}")
    print(f"F1:       {test_f1:.3f}")

    # Get oracle actions on test set
    test_probs_for_true = np.where(y_test[:, None] == 1, test_probs, 1 - test_probs)
    oracle_actions = test_probs_for_true.argmax(axis=1)

    # Analyze test actions
    analyze_test_actions(test_actions, oracle_actions, test_preds, y_test, action_list)

    # Compare to best individual model
    best_model_name = max(
        action_list,
        key=lambda name: accuracy_score(y_test, models[name].predict(X_test))
    )
    best_model_acc = accuracy_score(y_test, models[best_model_name].predict(X_test))

    print(f"\n{'='*70}")
    print(f"COMPARISON")
    print(f"{'='*70}")
    print(f"Best individual model ({best_model_name}): {best_model_acc:.3f}")
    print(f"DQN meta-policy:                {test_acc:.3f}")
    print(f"Oracle (upper bound):           {accuracy_score(y_test, test_probs_for_true.argmax(axis=1) == np.arange(len(y_test))):.3f}")

    if test_acc > best_model_acc:
        improvement = test_acc - best_model_acc
        print(f"\n🎉 DQN improves over best model by {improvement:.3f} ({100*improvement/best_model_acc:.1f}%)")
    else:
        gap = best_model_acc - test_acc
        print(f"\n⚠️  DQN underperforms best model by {gap:.3f}")


if __name__ == "__main__":
    main()

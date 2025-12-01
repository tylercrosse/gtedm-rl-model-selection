"""
Minimal offline DQN for dynamic model selection on dropout data.

This is a thin, end-to-end scaffold to:
1) Load cached dropout samples
2) Train candidate base models on engineered features
3) Build an offline buffer with (state, action, reward) from validation predictions
4) Train a small DQN on the buffer to pick the best model per state

Run:
    uv run -m research.models.engagement_prediction.dqn_meta \
        --cache-path results/dropout_samples_obs14_pred14_1000.npz
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# Reuse tuned defaults from dropout_prediction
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
    actions: np.ndarray  # (N,)
    rewards: np.ndarray  # (N,)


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


def build_buffer(models, X_valid, X_valid_scaled, y_valid, baseline_probs=None) -> Buffer:
    """
    Reward = correctness vs baseline (default: logistic regression proba).
    If baseline_probs provided, reward = (logp_true - logp_true_baseline).
    Actions are indexed by model order.
    """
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

    # Greedy best action per sample (argmax over prob of true label)
    true_label = y_valid.reshape(-1, 1)
    # If label=1 use prob, else use 1-prob
    label_mat = np.where(true_label == 1, probs, 1.0 - probs)
    best_action = label_mat.argmax(axis=1)

    # Reward: log-prob lift over baseline
    if baseline_probs is None:
        baseline_probs = probs[:, action_list.index("lr")]
    baseline_logp = np.where(
        y_valid == 1, np.log(baseline_probs + 1e-8), np.log(1 - baseline_probs + 1e-8)
    )
    chosen_logp = np.log(
        np.where(y_valid == 1, probs[np.arange(len(y_valid)), best_action], 1 - probs[np.arange(len(y_valid)), best_action])
        + 1e-8
    )
    rewards = chosen_logp - baseline_logp  # positive if better than baseline

    states = np.concatenate([X_valid_scaled, probs], axis=1)

    return Buffer(states=states, actions=best_action, rewards=rewards)


def build_buffer_cv(
    X: np.ndarray,
    y: np.ndarray,
    scaler: StandardScaler,
    action_list: List[str],
    n_splits: int = 4,
) -> Buffer:
    """Build a larger buffer via CV folds on the training set."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    buffer_states: List[np.ndarray] = []
    buffer_actions: List[np.ndarray] = []
    buffer_rewards: List[np.ndarray] = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        fold_models = train_candidates(X_tr, y_tr)
        baseline_probs = fold_models["lr"].predict_proba(X_val)[:, 1]
        # Use scaled states for buffer
        X_val_scaled = scaler.transform(X_val)
        buf = build_buffer(
            fold_models, X_val, X_val_scaled, y_val, baseline_probs=baseline_probs
        )
        buffer_states.append(buf.states)
        buffer_actions.append(buf.actions)
        buffer_rewards.append(buf.rewards)
        print(f"  Fold {fold}: collected {len(y_val)} samples (reward mean {buf.rewards.mean():.4f})")

    return Buffer(
        states=np.concatenate(buffer_states, axis=0),
        actions=np.concatenate(buffer_actions, axis=0),
        rewards=np.concatenate(buffer_rewards, axis=0),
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
    return model, greedy_match, greedy_actions


def _parse_args():
    ap = argparse.ArgumentParser(description="Offline DQN for dropout model selection")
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
    return ap.parse_args()


def main():
    args = _parse_args()
    if not os.path.exists(args.cache_path):
        raise SystemExit(f"❌ Cache not found: {args.cache_path}")

    print(f"📦 Loading cache: {args.cache_path}")
    X_raw, y, courses = load_cache(args.cache_path)
    # Append simple modality flag to features if available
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

    print("🤖 Training candidate models (LR, RF, GB, stacking)...")
    models = train_candidates(X_train_full, y_train_full)
    # Quick baseline sanity check
    for name, model in models.items():
        pred = model.predict(X_test)
        acc = accuracy_score(y_test, pred)
        print(f"  • {name} (test acc): {acc:.3f}")

    print("📦 Building offline buffer via CV folds...")
    buffer = build_buffer_cv(
        X_train_full,
        y_train_full,
        scaler=scaler,
        action_list=list(models.keys()),
        n_splits=args.folds,
    )
    print(
        f"Buffer: states={buffer.states.shape}, actions={buffer.actions.shape}, "
        f"reward mean={buffer.rewards.mean():.4f}"
    )

    print("🏋️ Training DQN on buffer...")
    dqn_model, greedy_match, greedy_actions = train_dqn(
        buffer, num_actions=len(models), epochs=args.epochs
    )
    print(f"✅ DQN trained. Greedy action match to best-per-sample: {greedy_match:.3f}")

    # Evaluate DQN-chosen model accuracy
    action_list = list(models.keys())
    # For test set, use DQN on scaled states
    with torch.no_grad():
        # Concatenate model probabilities to state for test
        test_probs = []
        for name in action_list:
            test_probs.append(models[name].predict_proba(X_test)[:, 1])
        test_probs = np.stack(test_probs, axis=1)
        test_states = np.concatenate([X_test_scaled, test_probs], axis=1)
        test_states_tensor = torch.from_numpy(test_states).float()
        q_vals = dqn_model(test_states_tensor)
        test_actions = q_vals.argmax(dim=1).cpu().numpy()
    test_preds = []
    for idx, act in enumerate(test_actions):
        model_name = action_list[act]
        proba = models[model_name].predict_proba(X_test[idx : idx + 1])[:, 1]
        pred = (proba >= 0.5).astype(int)[0]
        test_preds.append(pred)
    test_acc = accuracy_score(y_test, np.array(test_preds))
    print(f"🎯 DQN policy accuracy on held-out test: {test_acc:.3f}")


if __name__ == "__main__":
    main()

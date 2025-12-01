"""
Contextual bandit meta-policy for model selection on dropout data.

This baseline treats model selection as supervised action prediction:
1) Train candidate models on train split (LR, RF, GB, calibrated RF, stacking)
2) On validation split, label each sample with the best action (highest true-label prob)
3) Train a simple meta-policy (MLP classifier) to predict actions from features
4) Evaluate meta-policy accuracy and induced prediction accuracy vs best single model

Run:
    uv run -m research.models.engagement_prediction.meta_policy_bandit \
        --cache-path results/dropout_samples_obs14_pred14_1000.npz
"""

from __future__ import annotations

import argparse
import os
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


def train_candidates(X_train, y_train) -> Dict[str, object]:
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
    for m in models.values():
        m.fit(X_train, y_train)
    return models


def build_labels(models: Dict[str, object], X_valid: np.ndarray, y_valid: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Label each sample with best action (max prob of true label) and soft targets."""
    action_list = list(models.keys())
    probs = []
    for name in action_list:
        proba = models[name].predict_proba(X_valid)[:, 1]
        probs.append(proba)
    probs = np.stack(probs, axis=1)  # (N, A)

    true_label = y_valid.reshape(-1, 1)
    label_mat = np.where(true_label == 1, probs, 1.0 - probs)
    best_action = label_mat.argmax(axis=1)
    # Soft targets: normalize label_mat rows to sum to 1 for KL training
    soft_targets = label_mat / (label_mat.sum(axis=1, keepdims=True) + 1e-8)
    return best_action, action_list, probs, soft_targets


class MetaPolicy(nn.Module):
    def __init__(self, input_dim: int, num_actions: int, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_actions),
        )

    def forward(self, x):
        return self.net(x)


def train_meta_policy(
    X: np.ndarray,
    soft_targets: np.ndarray,
    num_actions: int,
    epochs: int = 50,
    weight_decay: float = 1e-4,
    dropout: float = 0.2,
) -> MetaPolicy:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MetaPolicy(X.shape[1], num_actions, dropout=dropout).to(device)
    dataset = TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(soft_targets).float())
    loader = DataLoader(dataset, batch_size=64, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=weight_decay)
    kl = nn.KLDivLoss(reduction="batchmean")

    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for states, targets in loader:
            states, targets = states.to(device), targets.to(device)
            logits = model(states)
            log_probs = torch.log_softmax(logits, dim=1)
            loss = kl(log_probs, targets)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item() * states.size(0)
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:03d} | loss={total_loss/len(dataset):.4f}")
    return model


def evaluate_policy(
    meta_model: MetaPolicy,
    models: Dict[str, object],
    X_state: np.ndarray,
    X_raw: np.ndarray,
    y: np.ndarray,
    action_list: List[str],
) -> Tuple[float, float]:
    device = next(meta_model.parameters()).device
    with torch.no_grad():
        logits = meta_model(torch.from_numpy(X_state).float().to(device))
        actions = logits.argmax(dim=1).cpu().numpy()

    chosen_preds = []
    for idx, act in enumerate(actions):
        model_name = action_list[act]
        proba = models[model_name].predict_proba(X_raw[idx : idx + 1])[:, 1]
        pred = (proba >= 0.5).astype(int)[0]
        chosen_preds.append(pred)
    chosen_preds = np.array(chosen_preds)
    induced_acc = accuracy_score(y, chosen_preds)
    return actions.mean(), induced_acc  # actions mean is not useful; keeping signature simple


def _parse_args():
    ap = argparse.ArgumentParser(description="Contextual bandit meta-policy for dropout model selection")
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
        help="Meta-policy training epochs (default: 50)",
    )
    ap.add_argument(
        "--folds",
        type=int,
        default=4,
        help="Number of CV folds to build buffer labels (default: 4)",
    )
    return ap.parse_args()


def main():
    args = _parse_args()
    if not os.path.exists(args.cache_path):
        raise SystemExit(f"❌ Cache not found: {args.cache_path}")

    print(f"📦 Loading cache: {args.cache_path}")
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
    X_test_scaled = scaler.transform(X_test)

    print("🤖 Training candidate models (LR, RF, GB, calib RF, stacking)...")
    models = train_candidates(X_train_full, y_train_full)
    for name, model in models.items():
        pred = model.predict(X_test)
        acc = accuracy_score(y_test, pred)
        print(f"  • {name} (test acc): {acc:.3f}")

    # Build buffer labels via CV on training data
    print("🏷️  Building action labels from best model per sample (CV folds)...")
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42)
    buffer_states: List[np.ndarray] = []
    buffer_soft: List[np.ndarray] = []
    action_list = list(models.keys())
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train_full, y_train_full), start=1):
        X_tr, X_val = X_train_full[train_idx], X_train_full[val_idx]
        y_tr, y_val = y_train_full[train_idx], y_train_full[val_idx]
        fold_models = train_candidates(X_tr, y_tr)
        _, _, probs, soft_targets = build_labels(fold_models, X_val, y_val)
        X_val_scaled = scaler.transform(X_val)
        # State = scaled features concatenated with per-model probabilities
        state = np.concatenate([X_val_scaled, probs], axis=1)
        buffer_states.append(state)
        buffer_soft.append(soft_targets)
        print(f"  Fold {fold}: collected {len(y_val)} samples for buffer")

    X_buffer = np.concatenate(buffer_states, axis=0)
    y_soft = np.concatenate(buffer_soft, axis=0)
    print(f"Buffer size: {X_buffer.shape[0]} samples")

    print("🏋️ Training meta-policy (contextual bandit)...")
    meta_model = train_meta_policy(
        X_buffer,
        y_soft,
        num_actions=len(action_list),
        epochs=args.epochs,
        weight_decay=1e-4,
        dropout=0.2,
    )

    # Evaluate on held-out test (state = scaled features + per-model probs)
    test_probs = []
    for name in action_list:
        test_probs.append(models[name].predict_proba(X_test)[:, 1])
    test_probs = np.stack(test_probs, axis=1)
    X_test_state = np.concatenate([X_test_scaled, test_probs], axis=1)

    _, induced_acc = evaluate_policy(
        meta_model, models, X_test_state, X_test, y_test, action_list
    )
    print(f"🎯 Meta-policy induced prediction accuracy on test: {induced_acc:.3f}")


if __name__ == "__main__":
    main()

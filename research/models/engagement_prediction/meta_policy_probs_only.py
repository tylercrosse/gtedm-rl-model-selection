"""
Probabilities-only meta-policy baseline for model selection.

This is a critical ablation baseline that uses ONLY the model probabilities
(no engineered features) to select models. It answers the question:
"Is the DQN/bandit learning to exploit features, or just doing probability voting?"

Three variants:
1. Logistic Regression on concatenated probabilities
2. Small MLP on concatenated probabilities
3. Oracle (always pick best model per sample) - upper bound

Run:
    uv run -m research.models.engagement_prediction.meta_policy_probs_only \
        --cache-path results/dropout_samples_obs14_pred14_10000.npz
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
    """Train the 5 candidate base models."""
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
        print(f"  Training {name}...")
        model.fit(X_train, y_train)
    return models


class ProbsOnlyMLP(nn.Module):
    """Small MLP that takes ONLY model probabilities as input."""

    def __init__(self, num_models: int, hidden_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_models, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, num_models),  # Output: logits over actions
        )

    def forward(self, probs):
        return self.net(probs)


def build_cv_buffer(
    X: np.ndarray,
    y: np.ndarray,
    action_list: List[str],
    n_splits: int = 4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build training data for meta-policy via CV.
    Returns:
        probs_buffer: (N, num_models) - model probabilities
        best_actions: (N,) - oracle action (best model per sample)
        soft_targets: (N, num_models) - soft probability distribution over actions
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    all_probs = []
    all_actions = []
    all_soft = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        # Train models on this fold
        fold_models = train_candidates(X_tr, y_tr)

        # Get probabilities on validation fold
        probs = []
        for name in action_list:
            p = fold_models[name].predict_proba(X_val)[:, 1]  # P(dropout=1)
            probs.append(p)
        probs = np.stack(probs, axis=1)  # (n_val, num_models)

        # Determine best action per sample (highest probability of true label)
        probs_for_true_label = np.where(
            y_val[:, None] == 1, probs, 1 - probs
        )  # (n_val, num_models)
        best_action = probs_for_true_label.argmax(axis=1)

        # Create soft targets (normalized probability distribution)
        soft_targets = probs_for_true_label / (probs_for_true_label.sum(axis=1, keepdims=True) + 1e-8)

        all_probs.append(probs)
        all_actions.append(best_action)
        all_soft.append(soft_targets)

        print(f"  Fold {fold}: {len(y_val)} samples")

    return (
        np.concatenate(all_probs, axis=0),
        np.concatenate(all_actions, axis=0),
        np.concatenate(all_soft, axis=0),
    )


def train_logistic_selector(
    probs: np.ndarray,
    best_actions: np.ndarray,
    epochs: int = 100,
) -> LogisticRegression:
    """Train a simple logistic regression on probabilities to predict best action."""
    print("🔧 Training Logistic Regression selector (probs-only)...")
    model = LogisticRegression(max_iter=epochs, random_state=42, multi_class="multinomial")
    model.fit(probs, best_actions)
    train_acc = model.score(probs, best_actions)
    print(f"  ✅ Train action accuracy: {train_acc:.3f}")
    return model


def train_mlp_selector(
    probs: np.ndarray,
    soft_targets: np.ndarray,
    num_models: int,
    epochs: int = 50,
    batch_size: int = 64,
    hidden_dim: int = 32,
) -> ProbsOnlyMLP:
    """Train MLP selector on probabilities using soft targets (KL divergence)."""
    print(f"🔧 Training MLP selector (probs-only, hidden={hidden_dim})...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ProbsOnlyMLP(num_models, hidden_dim=hidden_dim).to(device)

    dataset = TensorDataset(
        torch.from_numpy(probs).float(),
        torch.from_numpy(soft_targets).float(),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    kl = nn.KLDivLoss(reduction="batchmean")

    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for batch_probs, batch_targets in loader:
            batch_probs = batch_probs.to(device)
            batch_targets = batch_targets.to(device)

            logits = model(batch_probs)
            log_probs = torch.log_softmax(logits, dim=1)
            loss = kl(log_probs, batch_targets)

            opt.zero_grad()
            loss.backward()
            opt.step()

            total_loss += loss.item() * batch_probs.size(0)

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:03d} | loss={total_loss/len(dataset):.4f}")

    return model


def evaluate_selector(
    selector,
    models: Dict[str, object],
    X_test: np.ndarray,
    y_test: np.ndarray,
    action_list: List[str],
    selector_type: str = "sklearn",
) -> Tuple[float, float, float, np.ndarray]:
    """
    Evaluate a meta-policy selector.
    Returns: (induced_accuracy, induced_auc, induced_f1, predictions)
    """
    # Get test probabilities
    test_probs = []
    for name in action_list:
        p = models[name].predict_proba(X_test)[:, 1]
        test_probs.append(p)
    test_probs = np.stack(test_probs, axis=1)  # (n_test, num_models)

    # Get actions from selector
    if selector_type == "sklearn":
        actions = selector.predict(test_probs)
    elif selector_type == "mlp":
        device = next(selector.parameters()).device
        with torch.no_grad():
            logits = selector(torch.from_numpy(test_probs).float().to(device))
            actions = logits.argmax(dim=1).cpu().numpy()
    elif selector_type == "oracle":
        # Oracle: always pick best model per sample
        probs_for_true = np.where(y_test[:, None] == 1, test_probs, 1 - test_probs)
        actions = probs_for_true.argmax(axis=1)
    else:
        raise ValueError(f"Unknown selector_type: {selector_type}")

    # Get predictions from selected models
    chosen_preds = []
    chosen_probs = []
    for idx, act in enumerate(actions):
        model_name = action_list[act]
        proba = models[model_name].predict_proba(X_test[idx : idx + 1])[:, 1][0]
        pred = int(proba >= 0.5)
        chosen_preds.append(pred)
        chosen_probs.append(proba)

    chosen_preds = np.array(chosen_preds)
    chosen_probs = np.array(chosen_probs)

    acc = accuracy_score(y_test, chosen_preds)
    auc = roc_auc_score(y_test, chosen_probs)
    f1 = f1_score(y_test, chosen_preds)

    return acc, auc, f1, chosen_preds


def _parse_args():
    ap = argparse.ArgumentParser(
        description="Probabilities-only meta-policy baseline for model selection"
    )
    ap.add_argument(
        "--cache-path",
        type=str,
        default="results/dropout_samples_obs14_pred14_1000.npz",
        help="Path to cached dropout samples (.npz)",
    )
    ap.add_argument(
        "--epochs-lr",
        type=int,
        default=100,
        help="Logistic regression max iterations (default: 100)",
    )
    ap.add_argument(
        "--epochs-mlp",
        type=int,
        default=50,
        help="MLP training epochs (default: 50)",
    )
    ap.add_argument(
        "--folds",
        type=int,
        default=4,
        help="Number of CV folds for buffer construction (default: 4)",
    )
    ap.add_argument(
        "--hidden-dim",
        type=int,
        default=32,
        help="Hidden dimension for MLP (default: 32)",
    )
    return ap.parse_args()


def main():
    args = _parse_args()
    if not os.path.exists(args.cache_path):
        raise SystemExit(f"❌ Cache not found: {args.cache_path}")

    print(f"📦 Loading cache: {args.cache_path}")
    X_raw, y, courses = load_cache(args.cache_path)

    # Add modality flag if available
    if courses is not None:
        modes = np.array([_is_online(c) for c in courses]).reshape(-1, 1)
        X = np.concatenate([X_raw, modes], axis=1)
    else:
        X = X_raw

    # Standard train/test split
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    print("🤖 Training candidate models on full train set...")
    models = train_candidates(X_train_full, y_train_full)
    action_list = list(models.keys())

    # Baseline: individual model performance
    print("\n📊 Baseline model performance on test set:")
    for name in action_list:
        pred = models[name].predict(X_test)
        proba = models[name].predict_proba(X_test)[:, 1]
        acc = accuracy_score(y_test, pred)
        auc = roc_auc_score(y_test, proba)
        f1 = f1_score(y_test, pred)
        print(f"  • {name:12s} | acc={acc:.3f} | auc={auc:.3f} | f1={f1:.3f}")

    # Build CV buffer (probabilities only!)
    print(f"\n🏷️  Building CV buffer (probs-only, {args.folds} folds)...")
    probs_buffer, best_actions_buffer, soft_targets_buffer = build_cv_buffer(
        X_train_full, y_train_full, action_list, n_splits=args.folds
    )
    print(f"Buffer shape: {probs_buffer.shape}")

    # Train final models on full training set for test evaluation
    print("\n🤖 Re-training candidate models on full train set for test eval...")
    test_models = train_candidates(X_train_full, y_train_full)

    # ========== Variant 1: Logistic Regression ==========
    lr_selector = train_logistic_selector(
        probs_buffer, best_actions_buffer, epochs=args.epochs_lr
    )
    lr_acc, lr_auc, lr_f1, _ = evaluate_selector(
        lr_selector, test_models, X_test, y_test, action_list, selector_type="sklearn"
    )
    print(f"✅ Logistic selector (test) | acc={lr_acc:.3f} | auc={lr_auc:.3f} | f1={lr_f1:.3f}")

    # ========== Variant 2: MLP ==========
    mlp_selector = train_mlp_selector(
        probs_buffer,
        soft_targets_buffer,
        num_models=len(action_list),
        epochs=args.epochs_mlp,
        hidden_dim=args.hidden_dim,
    )
    mlp_acc, mlp_auc, mlp_f1, _ = evaluate_selector(
        mlp_selector, test_models, X_test, y_test, action_list, selector_type="mlp"
    )
    print(f"✅ MLP selector (test)      | acc={mlp_acc:.3f} | auc={mlp_auc:.3f} | f1={mlp_f1:.3f}")

    # ========== Variant 3: Oracle (upper bound) ==========
    oracle_acc, oracle_auc, oracle_f1, _ = evaluate_selector(
        None, test_models, X_test, y_test, action_list, selector_type="oracle"
    )
    print(f"✅ Oracle (test)            | acc={oracle_acc:.3f} | auc={oracle_auc:.3f} | f1={oracle_f1:.3f}")

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY: Probabilities-Only Meta-Policy Baselines")
    print("=" * 70)
    print(f"{'Method':<25s} | {'Accuracy':>8s} | {'AUC':>8s} | {'F1':>8s}")
    print("-" * 70)

    # Best individual model
    best_individual_acc = max(
        accuracy_score(y_test, models[name].predict(X_test)) for name in action_list
    )
    best_individual_name = max(
        action_list,
        key=lambda name: accuracy_score(y_test, models[name].predict(X_test))
    )
    print(f"Best individual ({best_individual_name:>8s}) | {best_individual_acc:>8.3f} | {'':>8s} | {'':>8s}")

    print(f"{'Logistic (probs-only)':<25s} | {lr_acc:>8.3f} | {lr_auc:>8.3f} | {lr_f1:>8.3f}")
    print(f"{'MLP (probs-only)':<25s} | {mlp_acc:>8.3f} | {mlp_auc:>8.3f} | {mlp_f1:>8.3f}")
    print(f"{'Oracle (upper bound)':<25s} | {oracle_acc:>8.3f} | {oracle_auc:>8.3f} | {oracle_f1:>8.3f}")
    print("=" * 70)

    # Key insight
    print("\n💡 Key Insight:")
    print(f"   If your DQN/bandit doesn't beat {mlp_acc:.3f}, it's not learning beyond")
    print(f"   simple probability voting. Oracle ceiling is {oracle_acc:.3f}.")


if __name__ == "__main__":
    main()

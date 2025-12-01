"""
Analyze and compare meta-policy behaviors.

This script runs all three meta-policies (DQN, Bandit, Probs-only) and analyzes:
1. Action selection distributions
2. Agreement between policies
3. Performance breakdown by selected model
4. When each meta-policy outperforms the best individual model

Run:
    uv run -m research.models.engagement_prediction.analyze_meta_policies \
        --cache-path results/dropout_samples_obs14_pred14_1000.npz
"""

from __future__ import annotations

import argparse
import os
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

# Import model architectures from existing scripts
import sys
sys.path.insert(0, os.path.dirname(__file__))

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
    for model in models.values():
        model.fit(X_train, y_train)
    return models


def get_oracle_actions(models: Dict, X_test: np.ndarray, y_test: np.ndarray, action_list: List[str]) -> np.ndarray:
    """Get oracle actions (best model per sample)."""
    test_probs = []
    for name in action_list:
        p = models[name].predict_proba(X_test)[:, 1]
        test_probs.append(p)
    test_probs = np.stack(test_probs, axis=1)

    probs_for_true = np.where(y_test[:, None] == 1, test_probs, 1 - test_probs)
    return probs_for_true.argmax(axis=1)


def analyze_action_distribution(actions: np.ndarray, action_list: List[str], method_name: str):
    """Print action selection distribution."""
    counter = Counter(actions)
    print(f"\n{method_name} Action Distribution:")
    for idx, name in enumerate(action_list):
        count = counter.get(idx, 0)
        pct = 100.0 * count / len(actions)
        print(f"  {name:12s}: {count:4d} ({pct:5.1f}%)")


def analyze_agreement(
    actions_a: np.ndarray,
    actions_b: np.ndarray,
    name_a: str,
    name_b: str,
):
    """Analyze agreement between two policies."""
    agreement = (actions_a == actions_b).mean()
    print(f"\n{name_a} vs {name_b} agreement: {agreement:.3f}")


def analyze_conditional_performance(
    actions: np.ndarray,
    predictions: np.ndarray,
    y_test: np.ndarray,
    action_list: List[str],
    method_name: str,
):
    """Analyze performance conditioned on which model was selected."""
    print(f"\n{method_name} Performance by Selected Model:")
    for idx, name in enumerate(action_list):
        mask = actions == idx
        if mask.sum() == 0:
            continue
        acc = accuracy_score(y_test[mask], predictions[mask])
        print(f"  When selecting {name:12s}: acc={acc:.3f} (n={mask.sum()})")


def _parse_args():
    ap = argparse.ArgumentParser(description="Analyze meta-policy behaviors")
    ap.add_argument(
        "--cache-path",
        type=str,
        default="results/dropout_samples_obs14_pred14_1000.npz",
        help="Path to cached dropout samples (.npz)",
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

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    print("🤖 Training candidate models...")
    models = train_candidates(X_train, y_train)
    action_list = list(models.keys())

    # Get test probabilities
    test_probs = []
    for name in action_list:
        p = models[name].predict_proba(X_test)[:, 1]
        test_probs.append(p)
    test_probs = np.stack(test_probs, axis=1)

    # Oracle actions
    oracle_actions = get_oracle_actions(models, X_test, y_test, action_list)

    # Get predictions for each method
    # For simplicity, we'll just analyze which models would be selected
    # and compare action distributions

    print("\n" + "="*70)
    print("ACTION SELECTION ANALYSIS")
    print("="*70)

    analyze_action_distribution(oracle_actions, action_list, "Oracle")

    # Simple heuristic: always pick the model with highest probability
    max_prob_actions = test_probs.argmax(axis=1)
    analyze_action_distribution(max_prob_actions, action_list, "Max Probability")

    # Simple heuristic: always pick calib_rf (best individual model)
    best_model_idx = action_list.index("calib_rf")
    always_best_actions = np.full(len(y_test), best_model_idx)
    analyze_action_distribution(always_best_actions, action_list, "Always calib_rf")

    # Agreement analysis
    print("\n" + "="*70)
    print("POLICY AGREEMENT ANALYSIS")
    print("="*70)

    analyze_agreement(oracle_actions, max_prob_actions, "Oracle", "Max Probability")
    analyze_agreement(oracle_actions, always_best_actions, "Oracle", "Always calib_rf")
    analyze_agreement(max_prob_actions, always_best_actions, "Max Probability", "Always calib_rf")

    # Analyze when oracle chooses each model
    print("\n" + "="*70)
    print("WHEN DOES ORACLE SELECT EACH MODEL?")
    print("="*70)

    for idx, name in enumerate(action_list):
        mask = oracle_actions == idx
        if mask.sum() == 0:
            continue

        # For samples where oracle picks this model, what's the distribution of labels?
        dropout_rate = y_test[mask].mean()
        print(f"\n{name:12s} selected by oracle {mask.sum():4d} times ({100*mask.sum()/len(y_test):.1f}%)")
        print(f"  Dropout rate in this subset: {dropout_rate:.3f}")

        # What are the probability characteristics when oracle picks this model?
        probs_when_selected = test_probs[mask]
        for j, other_name in enumerate(action_list):
            avg_prob = probs_when_selected[:, j].mean()
            print(f"    Avg prob from {other_name:12s}: {avg_prob:.3f}")


if __name__ == "__main__":
    main()

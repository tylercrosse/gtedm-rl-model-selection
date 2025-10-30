"""
Temporal Sequence Baseline for Grade Prediction
===============================================

This module provides a lightweight RNN baseline that consumes per-day activity
sequences for each learner within the early prediction horizon. It reuses the
ClickHouse-powered data collection pipeline but keeps feature extraction and
model training separate from the aggregate, tree-based models defined in
``grade_threshold_prediction.py``.

The goal is to create a simple sequential baseline (GRU) without refactoring the
existing feature engineering code. The workflow is:

1. Retrieve candidate user/course pairs with sufficient interaction.
2. For each pair, build a fixed-length sequence of daily activity counts for the
   first ``horizon_days`` after the first recorded event.
3. Train a small GRU classifier on the resulting tensors.

Run ``python -m research.models.grade_prediction.temporal_sequence_baseline`` to
train the baseline locally.
"""

from __future__ import annotations

import os
import signal
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:  # pragma: no cover - handled at runtime
    torch = None  # type: ignore[assignment]

from .grade_threshold_prediction import (  # noqa: E402
    EVENTS_TABLE,
    GRADE_THRESHOLDS,
    PREDICTION_HORIZON_DAYS,
    _categorize_event,
    _quote_literal,
    create_clickhouse_client,
    get_final_grade,
    get_grade_label,
)

# Global shutdown flag mirrors grade_threshold_prediction for consistency.
shutdown_requested = False


def signal_handler(signum, frame):
    """Handle interrupt signals for graceful shutdown."""
    del frame  # unused
    global shutdown_requested
    print(f"\n⚠️  Received signal {signum}. Requesting graceful shutdown...")
    shutdown_requested = True

    if signum == signal.SIGINT:
        print("💥 Force quitting...")
        sys.exit(1)


def _fetch_candidate_pairs(client, sample_size: int) -> pd.DataFrame:
    """Fetch candidate user/course pairs with minimal activity thresholds."""
    return client.query_df(
        f"""
        SELECT
            user_id,
            course_id,
            MIN(toDate(event_time)) AS enrollment_date,
            MAX(toDate(event_time)) AS last_activity_date,
            COUNT(*) AS total_events,
            COUNT(DISTINCT toDate(event_time)) AS active_days
        FROM {EVENTS_TABLE}
        WHERE user_id != ''
          AND course_id != ''
        GROUP BY user_id, course_id
        HAVING total_events >= 10
           AND active_days >= 3
        ORDER BY rand()
        LIMIT {sample_size * 2}
        """
    )


def _fetch_daily_sequence(
    client, user_id: str, course_id: str, horizon_days: int
) -> Optional[np.ndarray]:
    """Return a horizon-length daily sequence of activity counts."""
    events_df = client.query_df(
        f"""
        SELECT
            event_time,
            event_type
        FROM {EVENTS_TABLE}
        WHERE user_id = {_quote_literal(user_id)}
          AND course_id = {_quote_literal(course_id)}
          AND toDate(event_time) >= (
              SELECT MIN(toDate(event_time))
              FROM {EVENTS_TABLE}
              WHERE user_id = {_quote_literal(user_id)}
                AND course_id = {_quote_literal(course_id)}
          )
          AND toDate(event_time) <= (
              SELECT MIN(toDate(event_time)) + INTERVAL {horizon_days} DAY
              FROM {EVENTS_TABLE}
              WHERE user_id = {_quote_literal(user_id)}
                AND course_id = {_quote_literal(course_id)}
          )
        ORDER BY event_time
        """
    )

    if events_df.empty:
        return None

    events_df["event_time"] = pd.to_datetime(events_df["event_time"])
    events_df["event_category"] = events_df["event_type"].apply(_categorize_event)

    start_day = events_df["event_time"].dt.floor("D").min()
    events_df["day_index"] = (
        events_df["event_time"].dt.floor("D") - start_day
    ).dt.days

    feature_names = [
        "total_events",
        "video_events",
        "problem_events",
        "social_events",
        "completion_events",
        "other_events",
    ]
    daily_matrix = np.zeros((horizon_days, len(feature_names)), dtype=np.float32)

    for day_idx, day_df in events_df.groupby("day_index"):
        if day_idx < 0 or day_idx >= horizon_days:
            continue

        counts = day_df["event_category"].value_counts()
        total_events = len(day_df)

        daily_matrix[day_idx, 0] = total_events
        daily_matrix[day_idx, 1] = counts.get("video", 0)
        daily_matrix[day_idx, 2] = counts.get("problem", 0)
        daily_matrix[day_idx, 3] = counts.get("social", 0)
        daily_matrix[day_idx, 4] = counts.get("completion", 0)
        daily_matrix[day_idx, 5] = counts.get("other", 0)

    if daily_matrix.sum() == 0:
        return None

    return daily_matrix


@dataclass
class TemporalSample:
    sequence: np.ndarray
    label: str
    user_id: str
    course_id: str


def build_temporal_dataset(
    client, sample_size: int, horizon_days: int
) -> Optional[List[TemporalSample]]:
    """Build a list of temporal samples ready for model training."""
    candidates = _fetch_candidate_pairs(client, sample_size)
    if candidates.empty:
        print("❌ No candidate user/course pairs available.")
        return None

    samples: List[TemporalSample] = []
    print(f"📊 Evaluating {len(candidates)} user/course pairs for temporal sequences…")

    for idx, row in enumerate(candidates.itertuples(index=False), start=1):
        if shutdown_requested:
            print("\n🛑 Shutdown requested. Aborting data preparation.")
            break

        if idx % 200 == 0:
            print(f"  • Scanned {idx}/{len(candidates)} pairs, collected {len(samples)} samples")

        user_id = row.user_id
        course_id = row.course_id

        final_grade = get_final_grade(client, user_id, course_id)
        if final_grade is None:
            continue

        grade_label = get_grade_label(final_grade)
        if grade_label is None:
            continue

        sequence = _fetch_daily_sequence(client, user_id, course_id, horizon_days)
        if sequence is None:
            continue

        samples.append(
            TemporalSample(
                sequence=sequence,
                label=grade_label,
                user_id=user_id,
                course_id=course_id,
            )
        )

        if len(samples) >= sample_size:
            break

    if not samples:
        print("❌ Unable to build any temporal samples with current constraints.")
        return None

    print(f"✅ Compiled {len(samples)} temporal sequences.")
    return samples


class GRUClassifier(nn.Module):
    """Simple GRU-based classifier that uses the final hidden state."""

    def __init__(self, input_size: int, hidden_size: int, num_layers: int, num_classes: int):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(p=0.2)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs, _ = self.gru(x)
        logits = self.fc(self.dropout(outputs[:, -1, :]))
        return logits


def _to_tensor_dataset(
    X: np.ndarray, y: np.ndarray
) -> TensorDataset:
    x_tensor = torch.from_numpy(X).float()
    y_tensor = torch.from_numpy(y).long()
    return TensorDataset(x_tensor, y_tensor)


def train_sequence_model(
    X: np.ndarray,
    y: np.ndarray,
    label_encoder: LabelEncoder,
    *,
    num_epochs: int = 20,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    hidden_size: int = 64,
    num_layers: int = 1,
) -> Tuple[GRUClassifier, Dict[str, float], Dict[str, float]]:
    """Train the GRU baseline and return the model and metrics."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = len(label_encoder.classes_)
    input_size = X.shape[2]

    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train.reshape(-1, input_size)).reshape(X_train.shape)
    X_valid_scaled = scaler.transform(X_valid.reshape(-1, input_size)).reshape(X_valid.shape)

    train_loader = DataLoader(
        _to_tensor_dataset(X_train_scaled, y_train),
        batch_size=batch_size,
        shuffle=True,
    )
    valid_loader = DataLoader(
        _to_tensor_dataset(X_valid_scaled, y_valid),
        batch_size=batch_size,
    )

    model = GRUClassifier(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_classes=num_classes,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(1, num_epochs + 1):
        model.train()
        epoch_loss = 0.0
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_X)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * batch_X.size(0)

        model.eval()
        with torch.no_grad():
            valid_logits = []
            valid_targets = []
            for batch_X, batch_y in valid_loader:
                batch_X = batch_X.to(device)
                logits = model(batch_X)
                valid_logits.append(logits.cpu())
                valid_targets.append(batch_y)

        valid_logits_tensor = torch.cat(valid_logits, dim=0)
        valid_targets_tensor = torch.cat(valid_targets, dim=0)
        valid_predictions = valid_logits_tensor.argmax(dim=1).numpy()
        valid_labels = valid_targets_tensor.numpy()
        valid_accuracy = accuracy_score(valid_labels, valid_predictions)

        print(
            f"Epoch {epoch:02d}/{num_epochs} "
            f"| train_loss={epoch_loss / len(X_train):.4f} "
            f"| valid_accuracy={valid_accuracy:.3f}"
        )

    # Final evaluation on validation split and formatted metrics
    report = classification_report(
        valid_labels,
        valid_predictions,
        target_names=label_encoder.classes_,
        output_dict=True,
        zero_division=0,
    )
    macro_f1 = report["macro avg"]["f1-score"]
    weighted_f1 = report["weighted avg"]["f1-score"]

    metrics = {
        "valid_accuracy": valid_accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
    }

    print("\n📋 Validation Classification Report:")
    print(
        classification_report(
            valid_labels,
            valid_predictions,
            target_names=label_encoder.classes_,
            zero_division=0,
        )
    )

    return model, metrics, {
        "scaler_mean": scaler.mean_,
        "scaler_scale": scaler.scale_,
    }


def _evaluate_flat_classifier(
    model,
    model_name: str,
    X_train: np.ndarray,
    X_valid: np.ndarray,
    y_train: np.ndarray,
    y_valid: np.ndarray,
    label_encoder: LabelEncoder,
    *,
    scale: bool = False,
    fit_kwargs: Optional[Dict] = None,
) -> Dict[str, float]:
    """Train and evaluate a flattened feature classifier with shared reporting."""
    if scale:
        scaler = StandardScaler()
        X_train_proc = scaler.fit_transform(X_train)
        X_valid_proc = scaler.transform(X_valid)
    else:
        X_train_proc, X_valid_proc = X_train, X_valid

    fit_kwargs = fit_kwargs or {}
    model.fit(X_train_proc, y_train, **fit_kwargs)

    y_pred = model.predict(X_valid_proc)
    report = classification_report(
        y_valid,
        y_pred,
        target_names=label_encoder.classes_,
        output_dict=True,
        zero_division=0,
    )

    print(f"\n📎 {model_name} Validation Report:")
    print(
        classification_report(
            y_valid,
            y_pred,
            target_names=label_encoder.classes_,
            zero_division=0,
        )
    )

    return {
        "valid_accuracy": accuracy_score(y_valid, y_pred),
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
    }


def train_logistic_baseline(
    X_train: np.ndarray,
    X_valid: np.ndarray,
    y_train: np.ndarray,
    y_valid: np.ndarray,
    label_encoder: LabelEncoder,
) -> Dict[str, float]:
    """Train a class-balanced multinomial logistic regression baseline."""
    clf = LogisticRegression(
        multi_class="multinomial",
        solver="saga",
        penalty="l2",
        C=1.0,
        class_weight="balanced",
        max_iter=5000,
    )
    return _evaluate_flat_classifier(
        clf,
        "Logistic Regression",
        X_train,
        X_valid,
        y_train,
        y_valid,
        label_encoder,
        scale=True,
    )


def train_random_forest_baseline(
    X_train: np.ndarray,
    X_valid: np.ndarray,
    y_train: np.ndarray,
    y_valid: np.ndarray,
    label_encoder: LabelEncoder,
) -> Dict[str, float]:
    """Train a random forest classifier on flattened sequence features."""
    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    return _evaluate_flat_classifier(
        clf,
        "Random Forest",
        X_train,
        X_valid,
        y_train,
        y_valid,
        label_encoder,
    )


def train_gradient_boosting_baseline(
    X_train: np.ndarray,
    X_valid: np.ndarray,
    y_train: np.ndarray,
    y_valid: np.ndarray,
    label_encoder: LabelEncoder,
) -> Dict[str, float]:
    """Train a gradient boosting classifier with class-balanced sample weights."""
    clf = GradientBoostingClassifier(
        learning_rate=0.05,
        n_estimators=300,
        subsample=0.8,
        max_depth=3,
        random_state=42,
    )

    classes = np.unique(y_train)
    class_weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    weight_lookup = dict(zip(classes, class_weights))
    sample_weight = np.array([weight_lookup[label] for label in y_train])

    return _evaluate_flat_classifier(
        clf,
        "Gradient Boosting",
        X_train,
        X_valid,
        y_train,
        y_valid,
        label_encoder,
        fit_kwargs={"sample_weight": sample_weight},
    )


def main():
    """Entry point for the temporal baseline training."""
    if torch is None:
        print(
            "❌ PyTorch is not installed. Install torch to train the temporal baseline "
            "(e.g., `pip install torch`)."
        )
        return

    print("🚀 Temporal Sequence Baseline (GRU) for Grade Prediction")
    print("=" * 70)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    client = create_clickhouse_client()

    try:
        samples = build_temporal_dataset(
            client=client,
            sample_size=2000,
            horizon_days=PREDICTION_HORIZON_DAYS,
        )

        if not samples:
            print("❌ No samples available. Exiting.")
            return

        sequences = np.stack([sample.sequence for sample in samples])
        labels = [sample.label for sample in samples]

        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(labels)

        class_distribution = dict(zip(label_encoder.classes_, np.bincount(y_encoded)))
        print(f"\n🔢 Class distribution (encoded): {class_distribution}")

        X_flat = sequences.reshape(sequences.shape[0], -1)
        (
            X_train_flat,
            X_valid_flat,
            y_train_flat,
            y_valid_flat,
        ) = train_test_split(
            X_flat, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42
        )

        logistic_metrics = train_logistic_baseline(
            X_train_flat, X_valid_flat, y_train_flat, y_valid_flat, label_encoder
        )
        print("\n🧮 Logistic Regression Metrics:")
        for metric_name, metric_value in logistic_metrics.items():
            print(f"   • {metric_name}: {metric_value:.3f}")

        rf_metrics = train_random_forest_baseline(
            X_train_flat, X_valid_flat, y_train_flat, y_valid_flat, label_encoder
        )
        print("\n🌲 Random Forest Metrics:")
        for metric_name, metric_value in rf_metrics.items():
            print(f"   • {metric_name}: {metric_value:.3f}")

        gb_metrics = train_gradient_boosting_baseline(
            X_train_flat, X_valid_flat, y_train_flat, y_valid_flat, label_encoder
        )
        print("\n🔥 Gradient Boosting Metrics:")
        for metric_name, metric_value in gb_metrics.items():
            print(f"   • {metric_name}: {metric_value:.3f}")

        model, metrics, scaler_state = train_sequence_model(
            sequences,
            y_encoded,
            label_encoder,
            num_epochs=15,
            batch_size=64,
            hidden_size=64,
            num_layers=1,
        )

        results_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "results",
        )
        os.makedirs(results_dir, exist_ok=True)

        metadata_path = os.path.join(results_dir, "temporal_baseline_metadata.npz")
        grade_threshold_keys = np.array(list(GRADE_THRESHOLDS.keys()))
        grade_threshold_bounds = np.array(
            [bounds for bounds in GRADE_THRESHOLDS.values()], dtype=np.float32
        )

        np.savez(
            metadata_path,
            label_classes=label_encoder.classes_,
            scaler_mean=scaler_state["scaler_mean"],
            scaler_scale=scaler_state["scaler_scale"],
            grade_threshold_keys=grade_threshold_keys,
            grade_threshold_bounds=grade_threshold_bounds,
            horizon_days=np.array([PREDICTION_HORIZON_DAYS], dtype=np.int32),
        )

        print("\n💾 Saved scaler and label metadata to:")
        print(f"   • {metadata_path}")

        print("\n🎯 Validation Metrics:")
        for metric_name, metric_value in metrics.items():
            print(f"   • {metric_name}: {metric_value:.3f}")

    finally:
        print("\n🧹 Cleaning up...")
        if client is not None:
            client.close()
        print("✅ Done!")


if __name__ == "__main__":
    main()

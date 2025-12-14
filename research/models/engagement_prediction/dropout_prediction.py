"""
Dropout and Engagement Persistence Prediction
=============================================

This module provides models for predicting student dropout and engagement
persistence, which typically achieves higher accuracy (60-80%) compared to
fine-grained grade prediction (40-50%).

Key prediction tasks:
1. **Binary dropout prediction**: Will student be inactive for next N days?
2. **Engagement probability**: Likelihood of continued activity in future window
3. **Time-to-dropout**: Survival analysis for when student will disengage

The module reuses the ClickHouse data pipeline from grade prediction but
focuses on behavioral persistence rather than academic outcomes.

Run ``python -m research.models.engagement_prediction.dropout_prediction`` to
train models locally. Use ``--cache-path`` to persist collected sequences.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
from datetime import datetime
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
except ImportError:  # pragma: no cover - handled at runtime
    torch = None  # type: ignore[assignment]

from ..grade_prediction.grade_threshold_prediction import (
    EVENTS_TABLE,
    _categorize_event,
    _quote_literal,
    create_clickhouse_client,
)

# Configuration
OBSERVATION_WINDOW_DAYS = 14  # How many days to observe before prediction
PREDICTION_WINDOW_DAYS = 14  # Predict activity in next N days
DROPOUT_THRESHOLD_DAYS = 14  # No activity for N days = dropout

# Global shutdown flag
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
    """
    Fetch candidate user/course pairs with sufficient activity history.

    We need students with enough data to create an observation window
    and determine dropout status in the prediction window.
    """
    min_days = OBSERVATION_WINDOW_DAYS + PREDICTION_WINDOW_DAYS

    return client.query_df(
        f"""
        SELECT
            user_id,
            course_id,
            MIN(toDate(event_time)) AS first_activity_date,
            MAX(toDate(event_time)) AS last_activity_date,
            COUNT(*) AS total_events,
            COUNT(DISTINCT toDate(event_time)) AS active_days,
            dateDiff('day', MIN(toDate(event_time)), MAX(toDate(event_time))) AS span_days
        FROM {EVENTS_TABLE}
        WHERE user_id != ''
          AND course_id != ''
        GROUP BY user_id, course_id
        HAVING total_events >= 10
           AND active_days >= 3
           AND span_days >= {min_days}
        ORDER BY rand()
        LIMIT {sample_size * 3}
        """
    )


def _fetch_daily_sequence(
    client, user_id: str, course_id: str, start_date: str, num_days: int
) -> Optional[np.ndarray]:
    """
    Return a daily sequence of activity counts for a specific date range.

    Args:
        client: ClickHouse client
        user_id: Student identifier
        course_id: Course identifier
        start_date: Start date (YYYY-MM-DD format)
        num_days: Number of days to include in sequence

    Returns:
        Array of shape (num_days, num_features) or None if no data
    """
    events_df = client.query_df(
        f"""
        SELECT
            event_time,
            event_type
        FROM {EVENTS_TABLE}
        WHERE user_id = {_quote_literal(user_id)}
          AND course_id = {_quote_literal(course_id)}
          AND toDate(event_time) >= toDate({_quote_literal(start_date)})
          AND toDate(event_time) < toDate({_quote_literal(start_date)}) + INTERVAL {num_days} DAY
        ORDER BY event_time
        """
    )

    if events_df.empty:
        return None

    events_df["event_time"] = pd.to_datetime(events_df["event_time"])
    events_df["event_category"] = events_df["event_type"].apply(_categorize_event)

    start_day = pd.to_datetime(start_date)
    events_df["day_index"] = (events_df["event_time"].dt.floor("D") - start_day).dt.days

    feature_names = [
        "total_events",
        "video_events",
        "problem_events",
        "social_events",
        "completion_events",
        "seek_events",
        "speed_change_events",
        "other_events",
    ]
    daily_matrix = np.zeros((num_days, len(feature_names)), dtype=np.float32)

    for day_idx, day_df in events_df.groupby("day_index"):
        if day_idx < 0 or day_idx >= num_days:
            continue

        counts = day_df["event_category"].value_counts()
        total_events = len(day_df)

        daily_matrix[day_idx, 0] = total_events
        daily_matrix[day_idx, 1] = counts.get("video", 0)
        daily_matrix[day_idx, 2] = counts.get("problem", 0)
        daily_matrix[day_idx, 3] = counts.get("social", 0)
        daily_matrix[day_idx, 4] = counts.get("completion", 0)
        daily_matrix[day_idx, 5] = counts.get("seek_video", 0)
        daily_matrix[day_idx, 6] = counts.get("speed_change_video", 0)
        daily_matrix[day_idx, 7] = counts.get("other", 0)

    return daily_matrix


def _check_dropout_status(
    client,
    user_id: str,
    course_id: str,
    prediction_start_date: str,
    prediction_window_days: int,
) -> bool:
    """
    Check if student dropped out (no activity) during prediction window.

    Returns:
        True if student dropped out (no activity), False if still engaged
    """
    result = client.query_df(
        f"""
        SELECT COUNT(*) as event_count
        FROM {EVENTS_TABLE}
        WHERE user_id = {_quote_literal(user_id)}
          AND course_id = {_quote_literal(course_id)}
          AND toDate(event_time) >= toDate({_quote_literal(prediction_start_date)})
          AND toDate(event_time) < toDate({_quote_literal(prediction_start_date)})
              + INTERVAL {prediction_window_days} DAY
        """
    )

    return result.iloc[0]["event_count"] == 0


def _compute_engagement_features(sequence: np.ndarray) -> Dict[str, float]:
    """
    Compute aggregate engagement features from temporal sequence.

    These features capture patterns beyond raw activity counts:
    - Consistency: variance and gaps in activity
    - Trends: increasing vs decreasing engagement
    - Content diversity: breadth of interaction types
    - Recency: recent vs early activity

    Args:
        sequence: Array of shape (num_days, num_features)

    Returns:
        Dictionary of engineered features
    """
    total_events = sequence[:, 0]
    video_events = sequence[:, 1]
    problem_events = sequence[:, 2]
    social_events = sequence[:, 3]
    completion_events = sequence[:, 4]
    seek_events = sequence[:, 5]
    speed_change_events = sequence[:, 6]
    other_events = sequence[:, 7]

    # Basic aggregates
    total_count = total_events.sum()
    active_days = (total_events > 0).sum()

    features = {
        # Volume metrics
        "total_events": float(total_count),
        "active_days": float(active_days),
        "avg_events_per_day": float(total_count / len(total_events)),
        "avg_events_per_active_day": float(total_count / active_days)
        if active_days > 0
        else 0.0,
        # Content type distribution
        "video_ratio": float(video_events.sum() / total_count)
        if total_count > 0
        else 0.0,
        "problem_ratio": float(problem_events.sum() / total_count)
        if total_count > 0
        else 0.0,
        "social_ratio": float(social_events.sum() / total_count)
        if total_count > 0
        else 0.0,
        "completion_ratio": float(completion_events.sum() / total_count)
        if total_count > 0
        else 0.0,
        "seek_ratio": float(seek_events.sum() / total_count)
        if total_count > 0
        else 0.0,
        "speed_change_ratio": float(speed_change_events.sum() / total_count)
        if total_count > 0
        else 0.0,
        "seek_per_video_ratio": float(seek_events.sum() / video_events.sum())
        if video_events.sum() > 0
        else 0.0,
        # Consistency metrics
        "event_variance": float(np.var(total_events)),
        "event_std": float(np.std(total_events)),
        "max_events_single_day": float(total_events.max()),
        "max_gap_days": float(_compute_max_gap(total_events)),
        # Temporal patterns
        "days_since_last_activity": float(_days_since_last(total_events)),
        "first_week_ratio": float(total_events[:7].sum() / total_count)
        if total_count > 0 and len(total_events) >= 7
        else 0.0,
        "second_week_ratio": float(total_events[7:14].sum() / total_count)
        if total_count > 0 and len(total_events) >= 14
        else 0.0,
        "last_week_ratio": float(total_events[-7:].sum() / total_count)
        if total_count > 0
        else 0.0,
        # Trend indicators
        "engagement_trend": float(_compute_trend(total_events)),
        "peak_to_avg_ratio": float(total_events.max() / total_events.mean())
        if total_events.mean() > 0
        else 0.0,
        # Advanced engagement patterns
        "activity_concentration": float(_compute_gini_coefficient(total_events)),
        "streak_length": float(_compute_longest_streak(total_events)),
        "weekly_consistency": float(_compute_weekly_consistency(total_events)),
        "decay_rate": float(_compute_decay_rate(total_events)),
        # Content engagement depth
        "problem_per_video_ratio": float(problem_events.sum() / video_events.sum())
        if video_events.sum() > 0
        else 0.0,
        "completion_per_problem_ratio": float(
            completion_events.sum() / problem_events.sum()
        )
        if problem_events.sum() > 0
        else 0.0,
        "unique_event_types": float(
            np.sum(
                [
                    video_events.sum() > 0,
                    problem_events.sum() > 0,
                    social_events.sum() > 0,
                    completion_events.sum() > 0,
                    seek_events.sum() > 0,
                    speed_change_events.sum() > 0,
                    other_events.sum() > 0,
                ]
            )
        ),
        # Early vs late engagement
        "early_third_ratio": float(
            total_events[: len(total_events) // 3].sum() / total_count
        )
        if total_count > 0
        else 0.0,
        "middle_third_ratio": float(
            total_events[len(total_events) // 3 : 2 * len(total_events) // 3].sum()
            / total_count
        )
        if total_count > 0
        else 0.0,
        "late_third_ratio": float(
            total_events[2 * len(total_events) // 3 :].sum() / total_count
        )
        if total_count > 0
        else 0.0,
    }

    return features


def _compute_max_gap(daily_events: np.ndarray) -> int:
    """Compute maximum number of consecutive days with no activity."""
    active_days = daily_events > 0
    max_gap = 0
    current_gap = 0

    for is_active in active_days:
        if is_active:
            max_gap = max(max_gap, current_gap)
            current_gap = 0
        else:
            current_gap += 1

    return max(max_gap, current_gap)


def _days_since_last(daily_events: np.ndarray) -> int:
    """Compute days since last activity (from end of window)."""
    active_indices = np.where(daily_events > 0)[0]
    if len(active_indices) == 0:
        return len(daily_events)
    return len(daily_events) - active_indices[-1] - 1


def _compute_trend(daily_events: np.ndarray) -> float:
    """
    Compute engagement trend (positive = increasing, negative = decreasing).

    Uses simple linear regression slope on daily event counts.
    """
    if daily_events.sum() == 0:
        return 0.0

    x = np.arange(len(daily_events))
    # Simple least squares slope
    x_mean = x.mean()
    y_mean = daily_events.mean()

    numerator = ((x - x_mean) * (daily_events - y_mean)).sum()
    denominator = ((x - x_mean) ** 2).sum()

    if denominator == 0:
        return 0.0

    return numerator / denominator


def _compute_gini_coefficient(daily_events: np.ndarray) -> float:
    """
    Compute Gini coefficient of activity distribution.

    Measures inequality/concentration of activity across days.
    0 = perfectly uniform, 1 = all activity on one day
    """
    if daily_events.sum() == 0:
        return 0.0

    sorted_events = np.sort(daily_events)
    n = len(sorted_events)
    cumsum = np.cumsum(sorted_events)

    return (2 * np.sum((np.arange(n) + 1) * sorted_events)) / (n * cumsum[-1]) - (
        n + 1
    ) / n


def _compute_longest_streak(daily_events: np.ndarray) -> int:
    """Compute longest consecutive streak of active days."""
    active_days = daily_events > 0
    max_streak = 0
    current_streak = 0

    for is_active in active_days:
        if is_active:
            current_streak += 1
            max_streak = max(max_streak, current_streak)
        else:
            current_streak = 0

    return max_streak


def _compute_weekly_consistency(daily_events: np.ndarray) -> float:
    """
    Compute consistency of engagement across weeks.

    Returns coefficient of variation of weekly totals.
    Lower values = more consistent across weeks.
    """
    num_weeks = len(daily_events) // 7
    if num_weeks < 2:
        return 0.0

    weekly_totals = []
    for week in range(num_weeks):
        week_start = week * 7
        week_end = week_start + 7
        weekly_totals.append(daily_events[week_start:week_end].sum())

    weekly_totals = np.array(weekly_totals)
    if weekly_totals.mean() == 0:
        return 0.0

    # Coefficient of variation
    return weekly_totals.std() / weekly_totals.mean()


def _compute_decay_rate(daily_events: np.ndarray) -> float:
    """
    Compute rate of engagement decay over time.

    Compares first half to second half of observation window.
    Positive = increasing, negative = decreasing.
    """
    if daily_events.sum() == 0:
        return 0.0

    midpoint = len(daily_events) // 2
    first_half = daily_events[:midpoint].mean()
    second_half = daily_events[midpoint:].mean()

    if first_half == 0:
        return 0.0

    return (second_half - first_half) / first_half


@dataclass
class DropoutSample:
    """Training sample for dropout prediction."""

    sequence: np.ndarray  # Temporal sequence during observation window
    features: Dict[str, float]  # Engineered features
    dropped_out: bool  # Label: True if no activity in prediction window
    user_id: str
    course_id: str
    observation_start: str


def build_dropout_dataset(
    client,
    sample_size: int,
    observation_window_days: int,
    prediction_window_days: int,
) -> Optional[List[DropoutSample]]:
    """
    Build a dataset of dropout prediction samples.

    For each student/course pair:
    1. Get observation window (first N days of activity)
    2. Check if they were active in the next M days (dropout label)
    3. Create temporal sequence + engineered features

    Args:
        client: ClickHouse client
        sample_size: Target number of samples
        observation_window_days: Days to observe before prediction
        prediction_window_days: Days to check for continued activity

    Returns:
        List of DropoutSample objects or None if insufficient data
    """
    candidates = _fetch_candidate_pairs(client, sample_size)
    if candidates.empty:
        print("❌ No candidate user/course pairs available.")
        return None

    samples: List[DropoutSample] = []
    print(f"📊 Evaluating {len(candidates)} user/course pairs for dropout prediction…")

    for idx, row in enumerate(candidates.itertuples(index=False), start=1):
        if shutdown_requested:
            print("\n🛑 Shutdown requested. Aborting data preparation.")
            break

        if idx % 200 == 0:
            print(
                f"  • Scanned {idx}/{len(candidates)} pairs, collected {len(samples)} samples"
            )

        user_id = row.user_id
        course_id = row.course_id
        first_date = row.first_activity_date

        # Get observation window sequence
        observation_start = str(first_date)
        sequence = _fetch_daily_sequence(
            client, user_id, course_id, observation_start, observation_window_days
        )

        if sequence is None or sequence.sum() == 0:
            continue

        # Compute dropout label
        prediction_start = str(
            pd.to_datetime(first_date) + pd.Timedelta(days=observation_window_days)
        ).split()[0]

        dropped_out = _check_dropout_status(
            client, user_id, course_id, prediction_start, prediction_window_days
        )

        # Compute engineered features
        features = _compute_engagement_features(sequence)

        samples.append(
            DropoutSample(
                sequence=sequence,
                features=features,
                dropped_out=dropped_out,
                user_id=user_id,
                course_id=course_id,
                observation_start=observation_start,
            )
        )

        if len(samples) >= sample_size:
            break

    if not samples:
        print("❌ Unable to build any dropout samples with current constraints.")
        return None

    # Report class distribution
    dropout_count = sum(1 for s in samples if s.dropped_out)
    engaged_count = len(samples) - dropout_count
    print(f"\n✅ Compiled {len(samples)} dropout prediction samples:")
    print(
        f"   • Dropped out: {dropout_count} ({dropout_count / len(samples) * 100:.1f}%)"
    )
    print(
        f"   • Remained engaged: {engaged_count} ({engaged_count / len(samples) * 100:.1f}%)"
    )

    return samples


def _default_results_dir() -> str:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(script_dir))), "results"
    )


def _default_cache_path(
    observation_days: int, prediction_days: int, sample_size: int
) -> str:
    filename = (
        f"dropout_samples_obs{observation_days}_pred{prediction_days}_{sample_size}.npz"
    )
    return os.path.join(_default_results_dir(), filename)


def _load_cached_samples(
    cache_path: str,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], List[str]]]:
    """Load cached dropout samples if available."""
    if not os.path.exists(cache_path):
        return None

    data = np.load(cache_path, allow_pickle=True)
    sequences = data["sequences"]
    features = data["features"]
    labels = data["labels"]
    user_ids = data["user_ids"].tolist()
    course_ids = data["course_ids"].tolist()

    print(f"📦 Loaded {len(labels)} cached dropout samples from {cache_path}")
    return sequences, features, labels, user_ids, course_ids


def _save_cached_samples(
    cache_path: str,
    sequences: np.ndarray,
    features: np.ndarray,
    labels: np.ndarray,
    user_ids: List[str],
    course_ids: List[str],
    observation_days: int,
    prediction_days: int,
) -> None:
    """Save dropout samples to cache."""
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez_compressed(
        cache_path,
        sequences=sequences,
        features=features,
        labels=labels,
        user_ids=np.array(user_ids),
        course_ids=np.array(course_ids),
        observation_days=np.array([observation_days], dtype=np.int32),
        prediction_days=np.array([prediction_days], dtype=np.int32),
    )
    print(f"💾 Cached {len(labels)} dropout samples to {cache_path}")


def _make_metrics_record(
    model_name: str,
    accuracy: float,
    auc: float,
    *,
    observation_days: int,
    prediction_days: int,
    sample_size: int,
    dropout_rate: float,
    threshold: Optional[float] = None,
    precision: Optional[float] = None,
    recall: Optional[float] = None,
    f1: Optional[float] = None,
    pr_auc: Optional[float] = None,
) -> Dict[str, object]:
    """Create a standardized metrics record for logging."""
    return {
        "timestamp_utc": datetime.utcnow().isoformat(),
        "model": model_name,
        "accuracy": round(float(accuracy), 4),
        "auc_roc": round(float(auc), 4),
        "pr_auc": round(float(pr_auc), 4) if pr_auc is not None else np.nan,
        "threshold": round(float(threshold), 4) if threshold is not None else np.nan,
        "precision_at_threshold": round(float(precision), 4) if precision is not None else np.nan,
        "recall_at_threshold": round(float(recall), 4) if recall is not None else np.nan,
        "f1_at_threshold": round(float(f1), 4) if f1 is not None else np.nan,
        "observation_days": observation_days,
        "prediction_days": prediction_days,
        "sample_size": sample_size,
        "dropout_rate": round(float(dropout_rate), 4),
        "seed": 42,
    }


def _save_metrics_records(records: List[Dict[str, object]], results_dir: str) -> None:
    """Append metrics records to a CSV for reproducibility."""
    if not records:
        return

    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, "dropout_metrics.csv")
    df = pd.DataFrame(records)

    if os.path.exists(path):
        df_existing = pd.read_csv(path)
        # Union columns to handle schema evolution
        all_cols = sorted(set(df_existing.columns) | set(df.columns))
        df_existing = df_existing.reindex(columns=all_cols)
        df = df.reindex(columns=all_cols)
        df = pd.concat([df_existing, df], ignore_index=True)

    df.to_csv(path, index=False)
    print(f"\n🧾 Logged metrics to {path}")


def _best_threshold_stats(y_true: np.ndarray, y_proba: np.ndarray) -> Tuple[float, float, float, float, float]:
    """Return best-threshold stats maximizing F1 along the PR curve."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    # thresholds length = len(precision) - 1
    f1_scores = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-9, None)
    best_idx = int(np.nanargmax(f1_scores))
    best_threshold = thresholds[best_idx] if thresholds.size else 0.5
    return (
        best_threshold,
        float(precision[best_idx]),
        float(recall[best_idx]),
        float(f1_scores[best_idx]),
        float(average_precision_score(y_true, y_proba)),
    )


class GRUDropoutClassifier(nn.Module):
    """GRU-based binary dropout classifier."""

    def __init__(self, input_size: int, hidden_size: int, num_layers: int):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(p=0.3)
        self.fc = nn.Linear(hidden_size, 1)  # Binary classification

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs, _ = self.gru(x)
        logits = self.fc(self.dropout(outputs[:, -1, :]))
        return logits.squeeze(-1)


def train_dropout_gru(
    X: np.ndarray,
    y: np.ndarray,
    *,
    num_epochs: int = 20,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    hidden_size: int = 64,
    num_layers: int = 2,
    class_weight: Optional[np.ndarray] = None,
) -> Tuple[nn.Module, Dict[str, float]]:
    """Train GRU model for binary dropout prediction."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_size = X.shape[2]

    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Standardize sequences
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train.reshape(-1, input_size)).reshape(
        X_train.shape
    )
    X_valid_scaled = scaler.transform(X_valid.reshape(-1, input_size)).reshape(
        X_valid.shape
    )

    # Create data loaders
    train_dataset = TensorDataset(
        torch.from_numpy(X_train_scaled).float(),
        torch.from_numpy(y_train).float(),
    )

    # Weighted sampler for class imbalance
    if class_weight is not None:
        sample_weights = class_weight[y_train.astype(int)]
        sampler = WeightedRandomSampler(
            weights=torch.from_numpy(sample_weights.astype(np.float32)),
            num_samples=len(train_dataset),
            replacement=True,
        )
        train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler)
    else:
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    valid_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_valid_scaled).float(),
            torch.from_numpy(y_valid).float(),
        ),
        batch_size=batch_size,
    )

    model = GRUDropoutClassifier(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
    ).to(device)

    # Weighted loss for class imbalance
    pos_weight = None
    if class_weight is not None:
        pos_weight = torch.tensor([class_weight[1] / class_weight[0]], device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    print("\n🔄 Training GRU Dropout Classifier...")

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

        # Validation
        model.eval()
        with torch.no_grad():
            valid_logits = []
            valid_targets = []
            for batch_X, batch_y in valid_loader:
                batch_X = batch_X.to(device)
                logits = model(batch_X)
                valid_logits.append(torch.sigmoid(logits).cpu())
                valid_targets.append(batch_y)

        valid_probs = torch.cat(valid_logits, dim=0).numpy()
        valid_labels = torch.cat(valid_targets, dim=0).numpy()
        valid_preds = (valid_probs > 0.5).astype(int)

        valid_accuracy = accuracy_score(valid_labels, valid_preds)
        valid_auc = roc_auc_score(valid_labels, valid_probs)

        print(
            f"  Epoch {epoch:02d}/{num_epochs} "
            f"| loss={epoch_loss / len(X_train):.4f} "
            f"| acc={valid_accuracy:.3f} "
            f"| auc={valid_auc:.3f}"
        )

    # Final metrics
    metrics = {
        "accuracy": float(valid_accuracy),
        "auc_roc": float(valid_auc),
    }

    print("\n📊 GRU Classification Report:")
    print(
        classification_report(
            valid_labels,
            valid_preds,
            target_names=["Engaged", "Dropped Out"],
            zero_division=0,
        )
    )

    return model, metrics


def train_flat_dropout_classifier(
    X_train: np.ndarray,
    X_valid: np.ndarray,
    y_train: np.ndarray,
    y_valid: np.ndarray,
    model_name: str,
    model,
    **fit_kwargs,
) -> Dict[str, float]:
    """Train and evaluate a flat feature classifier for dropout prediction."""
    model.fit(X_train, y_train, **fit_kwargs)

    y_pred = model.predict(X_valid)
    y_proba = model.predict_proba(X_valid)[:, 1]

    accuracy = accuracy_score(y_valid, y_pred)
    auc = roc_auc_score(y_valid, y_proba)

    print(f"\n📊 {model_name} Classification Report:")
    print(
        classification_report(
            y_valid,
            y_pred,
            target_names=["Engaged", "Dropped Out"],
            zero_division=0,
        )
    )

    return {
        "accuracy": accuracy,
        "auc_roc": auc,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dropout prediction experiments for student engagement."
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=1000,
        help="Maximum number of samples to collect (default: 1000).",
    )
    parser.add_argument(
        "--observation-days",
        type=int,
        default=OBSERVATION_WINDOW_DAYS,
        help=f"Observation window in days (default: {OBSERVATION_WINDOW_DAYS}).",
    )
    parser.add_argument(
        "--prediction-days",
        type=int,
        default=PREDICTION_WINDOW_DAYS,
        help=f"Prediction window in days (default: {PREDICTION_WINDOW_DAYS}).",
    )
    parser.add_argument(
        "--cache-path",
        type=str,
        default=None,
        help="Path to cache file for dropout samples (.npz).",
    )
    parser.add_argument(
        "--refresh-cache",
        action="store_true",
        help="Force regeneration of cached samples.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable cache loading/persistence.",
    )
    parser.add_argument(
        "--gru-epochs",
        type=int,
        default=75,
        help="Number of epochs for GRU training (default: 75).",
    )
    parser.add_argument(
        "--skip-gru",
        action="store_true",
        help="Skip GRU training.",
    )
    return parser.parse_args()


def main():
    """Entry point for dropout prediction training."""
    if torch is None:
        print("⚠️  PyTorch not installed. GRU model will be skipped.")
        print("   Install with: pip install torch")

    args = _parse_args()
    observation_days = args.observation_days
    prediction_days = args.prediction_days
    sample_size = args.sample_size
    gru_epochs = args.gru_epochs

    results_dir = _default_results_dir()
    os.makedirs(results_dir, exist_ok=True)

    cache_path = args.cache_path or _default_cache_path(
        observation_days, prediction_days, sample_size
    )
    if args.no_cache:
        cache_path = None

    print("🎯 Dropout and Engagement Persistence Prediction")
    print("=" * 70)
    print(f"Configuration:")
    print(f"  • Observation window: {observation_days} days")
    print(f"  • Prediction window: {prediction_days} days")
    print(f"  • Target sample size: {sample_size}")
    print("=" * 70)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Load or build dataset
    sequences = None
    features = None
    labels = None
    samples = None

    if cache_path and not args.refresh_cache:
        cached = _load_cached_samples(cache_path)
        if cached is not None:
            sequences, features, labels, user_ids, course_ids = cached

    client = None

    try:
        if sequences is None or features is None or labels is None:
            client = create_clickhouse_client()
            samples = build_dropout_dataset(
                client=client,
                sample_size=sample_size,
                observation_window_days=observation_days,
                prediction_window_days=prediction_days,
            )

            if not samples:
                print("❌ No samples available. Exiting.")
                return

            # Convert to arrays
            sequences = np.stack([s.sequence for s in samples]).astype(np.float32)

            # Extract feature dict to array
            feature_names = sorted(samples[0].features.keys())
            features = np.array(
                [[s.features[name] for name in feature_names] for s in samples]
            ).astype(np.float32)

            labels = np.array([s.dropped_out for s in samples]).astype(int)
            user_ids = [s.user_id for s in samples]
            course_ids = [s.course_id for s in samples]

            if cache_path:
                _save_cached_samples(
                    cache_path,
                    sequences,
                    features,
                    labels,
                    user_ids,
                    course_ids,
                    observation_days,
                    prediction_days,
                )

        # Compute class weights for imbalanced data
        class_weights = compute_class_weight(
            class_weight="balanced",
            classes=np.array([0, 1]),
            y=labels,
        )

        print(
            f"\n⚖️  Class weights: Engaged={class_weights[0]:.3f}, Dropped={class_weights[1]:.3f}"
        )

        # Split data
        X_seq_train, X_seq_valid, y_train, y_valid = train_test_split(
            sequences, labels, test_size=0.2, stratify=labels, random_state=42
        )

        X_feat_train, X_feat_valid, _, _ = train_test_split(
            features, labels, test_size=0.2, stratify=labels, random_state=42
        )

        # Train baseline models on engineered features
        print("\n" + "=" * 70)
        print("BASELINE MODELS (Engineered Features)")
        print("=" * 70)

        metrics_records: List[Dict[str, object]] = []
        dropout_rate = float(labels.mean())

        # Logistic Regression
        lr_model = LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42,
        )
        scaler = StandardScaler()
        X_feat_train_scaled = scaler.fit_transform(X_feat_train)
        X_feat_valid_scaled = scaler.transform(X_feat_valid)

        lr_metrics = train_flat_dropout_classifier(
            X_feat_train_scaled,
            X_feat_valid_scaled,
            y_train,
            y_valid,
            "Logistic Regression",
            lr_model,
        )
        print(
            f"\n📈 Logistic Regression: Accuracy={lr_metrics['accuracy']:.3f}, AUC={lr_metrics['auc_roc']:.3f}"
        )
        lr_valid_proba = lr_model.predict_proba(X_feat_valid_scaled)[:, 1]
        lr_thresh, lr_prec, lr_rec, lr_f1, lr_pr_auc = _best_threshold_stats(
            y_valid, lr_valid_proba
        )
        metrics_records.append(
            _make_metrics_record(
                "logistic_regression",
                lr_metrics["accuracy"],
                lr_metrics["auc_roc"],
                observation_days=observation_days,
                prediction_days=prediction_days,
                sample_size=sample_size,
                dropout_rate=dropout_rate,
                threshold=lr_thresh,
                precision=lr_prec,
                recall=lr_rec,
                f1=lr_f1,
                pr_auc=lr_pr_auc,
            )
        )

        # Random Forest
        rf_model = RandomForestClassifier(
            n_estimators=400,
            max_depth=16,
            min_samples_split=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        rf_metrics = train_flat_dropout_classifier(
            X_feat_train,
            X_feat_valid,
            y_train,
            y_valid,
            "Random Forest",
            rf_model,
        )
        print(
            f"\n🌲 Random Forest: Accuracy={rf_metrics['accuracy']:.3f}, AUC={rf_metrics['auc_roc']:.3f}"
        )
        rf_valid_proba = rf_model.predict_proba(X_feat_valid)[:, 1]
        rf_thresh, rf_prec, rf_rec, rf_f1, rf_pr_auc = _best_threshold_stats(
            y_valid, rf_valid_proba
        )
        metrics_records.append(
            _make_metrics_record(
                "random_forest",
                rf_metrics["accuracy"],
                rf_metrics["auc_roc"],
                observation_days=observation_days,
                prediction_days=prediction_days,
                sample_size=sample_size,
                dropout_rate=dropout_rate,
                threshold=rf_thresh,
                precision=rf_prec,
                recall=rf_rec,
                f1=rf_f1,
                pr_auc=rf_pr_auc,
            )
        )

        # Feature importance analysis
        # Feature importance analysis
        if samples:
            feature_names = sorted(samples[0].features.keys())
        else:
            # If loaded from cache, samples is None, so we reconstruct feature names
            # using the first sequence from the loaded data
            feature_names = sorted(_compute_engagement_features(sequences[0]).keys())
        importances = rf_model.feature_importances_
        indices = np.argsort(importances)[::-1]

        print("\n📊 Top 10 Most Important Features (Random Forest):")
        for i in range(min(10, len(feature_names))):
            idx = indices[i]
            print(f"   {i + 1}. {feature_names[idx]}: {importances[idx]:.4f}")

        # Gradient Boosting
        sample_weight = class_weights[y_train]
        gb_model = GradientBoostingClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=3,
            random_state=42,
        )
        gb_metrics = train_flat_dropout_classifier(
            X_feat_train,
            X_feat_valid,
            y_train,
            y_valid,
            "Gradient Boosting",
            gb_model,
            sample_weight=sample_weight,
        )
        print(
            f"\n🔥 Gradient Boosting: Accuracy={gb_metrics['accuracy']:.3f}, AUC={gb_metrics['auc_roc']:.3f}"
        )
        gb_valid_proba = gb_model.predict_proba(X_feat_valid)[:, 1]
        gb_thresh, gb_prec, gb_rec, gb_f1, gb_pr_auc = _best_threshold_stats(
            y_valid, gb_valid_proba
        )
        metrics_records.append(
            _make_metrics_record(
                "gradient_boosting",
                gb_metrics["accuracy"],
                gb_metrics["auc_roc"],
                observation_days=observation_days,
                prediction_days=prediction_days,
                sample_size=sample_size,
                dropout_rate=dropout_rate,
                threshold=gb_thresh,
                precision=gb_prec,
                recall=gb_rec,
                f1=gb_f1,
                pr_auc=gb_pr_auc,
            )
        )

        # Simple soft-voting ensemble over feature models
        try:
            ensemble_proba = (
                lr_valid_proba + rf_valid_proba + gb_valid_proba
            ) / 3.0
            ensemble_pred = (ensemble_proba >= 0.5).astype(int)
            ensemble_accuracy = accuracy_score(y_valid, ensemble_pred)
            ensemble_auc = roc_auc_score(y_valid, ensemble_proba)
            ens_thresh, ens_prec, ens_rec, ens_f1, ens_pr_auc = _best_threshold_stats(
                y_valid, ensemble_proba
            )
            print(
                f"\n🤝 Soft-Vote Ensemble (LR+RF+GB): "
                f"Accuracy={ensemble_accuracy:.3f}, AUC={ensemble_auc:.3f}"
            )
            metrics_records.append(
                _make_metrics_record(
                    "soft_vote_lr_rf_gb",
                    ensemble_accuracy,
                    ensemble_auc,
                    observation_days=observation_days,
                    prediction_days=prediction_days,
                    sample_size=sample_size,
                    dropout_rate=dropout_rate,
                    threshold=ens_thresh,
                    precision=ens_prec,
                    recall=ens_rec,
                    f1=ens_f1,
                    pr_auc=ens_pr_auc,
                )
            )
        except Exception as exc:  # pragma: no cover - defensive
            print(f"⚠️  Unable to compute soft-vote ensemble: {exc}")

        # Stacking ensemble (LR with scaling, RF, GB -> meta LR)
        stacking_estimators = [
            (
                "lr",
                Pipeline(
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
                ),
            ),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=400,
                    max_depth=16,
                    min_samples_split=2,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
            (
                "gb",
                GradientBoostingClassifier(
                    n_estimators=300,
                    learning_rate=0.05,
                    max_depth=3,
                    random_state=42,
                ),
            ),
        ]

        stacking_clf = StackingClassifier(
            estimators=stacking_estimators,
            final_estimator=LogisticRegression(max_iter=1000, random_state=42),
            stack_method="predict_proba",
            passthrough=False,
            cv=3,
            n_jobs=-1,
        )

        stacking_clf.fit(X_feat_train, y_train)
        stack_valid_proba = stacking_clf.predict_proba(X_feat_valid)[:, 1]
        stack_pred = (stack_valid_proba >= 0.5).astype(int)
        stack_accuracy = accuracy_score(y_valid, stack_pred)
        stack_auc = roc_auc_score(y_valid, stack_valid_proba)
        stack_thresh, stack_prec, stack_rec, stack_f1, stack_pr_auc = (
            _best_threshold_stats(y_valid, stack_valid_proba)
        )
        print(
            f"\n🧱 Stacking Ensemble: Accuracy={stack_accuracy:.3f}, AUC={stack_auc:.3f}"
        )
        metrics_records.append(
            _make_metrics_record(
                "stacking_lr_rf_gb",
                stack_accuracy,
                stack_auc,
                observation_days=observation_days,
                prediction_days=prediction_days,
                sample_size=sample_size,
                dropout_rate=dropout_rate,
                threshold=stack_thresh,
                precision=stack_prec,
                recall=stack_rec,
                f1=stack_f1,
                pr_auc=stack_pr_auc,
            )
        )

        # Calibrated RF (isotonic)
        from sklearn.calibration import CalibratedClassifierCV

        rf_base_for_calib = RandomForestClassifier(
            n_estimators=400,
            max_depth=16,
            min_samples_split=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        calib_clf = CalibratedClassifierCV(
            rf_base_for_calib, method="isotonic", cv=3, n_jobs=-1
        )
        calib_clf.fit(X_feat_train, y_train)
        calib_valid_proba = calib_clf.predict_proba(X_feat_valid)[:, 1]
        calib_pred = (calib_valid_proba >= 0.5).astype(int)
        calib_accuracy = accuracy_score(y_valid, calib_pred)
        calib_auc = roc_auc_score(y_valid, calib_valid_proba)
        calib_thresh, calib_prec, calib_rec, calib_f1, calib_pr_auc = (
            _best_threshold_stats(y_valid, calib_valid_proba)
        )
        print(
            f"\n🎯 Calibrated RF (isotonic): Accuracy={calib_accuracy:.3f}, AUC={calib_auc:.3f}"
        )
        metrics_records.append(
            _make_metrics_record(
                "calibrated_rf_isotonic",
                calib_accuracy,
                calib_auc,
                observation_days=observation_days,
                prediction_days=prediction_days,
                sample_size=sample_size,
                dropout_rate=dropout_rate,
                threshold=calib_thresh,
                precision=calib_prec,
                recall=calib_rec,
                f1=calib_f1,
                pr_auc=calib_pr_auc,
            )
        )

        # Train GRU on temporal sequences
        if torch is not None and not args.skip_gru:
            print("\n" + "=" * 70)
            print("TEMPORAL MODEL (GRU on Sequences)")
            print("=" * 70)

            gru_model, gru_metrics = train_dropout_gru(
                sequences,
                labels,
                num_epochs=gru_epochs,
                batch_size=64,
                hidden_size=64,
                num_layers=2,
                class_weight=class_weights,
            )
            print(
                f"\n🎯 GRU: Accuracy={gru_metrics['accuracy']:.3f}, AUC={gru_metrics['auc_roc']:.3f}"
            )
            metrics_records.append(
                _make_metrics_record(
                    "gru_temporal",
                    gru_metrics["accuracy"],
                    gru_metrics["auc_roc"],
                    observation_days=observation_days,
                    prediction_days=prediction_days,
                    sample_size=sample_size,
                    dropout_rate=dropout_rate,
                )
            )

        # Summary
        print("\n" + "=" * 70)
        print("SUMMARY")
        print("=" * 70)
        print("Model Performance (Accuracy / AUC-ROC):")
        print(
            f"  • Logistic Regression: {lr_metrics['accuracy']:.3f} / {lr_metrics['auc_roc']:.3f}"
        )
        print(
            f"  • Random Forest:       {rf_metrics['accuracy']:.3f} / {rf_metrics['auc_roc']:.3f}"
        )
        print(
            f"  • Gradient Boosting:   {gb_metrics['accuracy']:.3f} / {gb_metrics['auc_roc']:.3f}"
        )
        if "ensemble_proba" in locals():
            print(
                f"  • Soft-Vote Ensemble:  {ensemble_accuracy:.3f} / {ensemble_auc:.3f}"
            )
        if "stack_accuracy" in locals():
            print(f"  • Stacking Ensemble:   {stack_accuracy:.3f} / {stack_auc:.3f}")
        if "calib_accuracy" in locals():
            print(f"  • Calibrated RF:       {calib_accuracy:.3f} / {calib_auc:.3f}")
        if torch is not None and "gru_metrics" in locals():
            print(
                f"  • GRU (temporal):      {gru_metrics['accuracy']:.3f} / {gru_metrics['auc_roc']:.3f}"
            )
        _save_metrics_records(metrics_records, results_dir)

    finally:
        if client is not None:
            client.close()
        print("\n✅ Done!")


if __name__ == "__main__":
    main()

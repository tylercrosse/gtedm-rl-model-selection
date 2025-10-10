"""
Feature extraction utilities for the course completion prediction model.
"""

import pandas as pd
import clickhouse_connect
from typing import Dict, Optional
from clickhouse_connect.driver.client import Client as ClickHouseClient
from ..config import config


def _categorize_event(event_type: str) -> str:
    """Map raw event types to broader behavioral categories."""
    if not isinstance(event_type, str):
        return "other"
    lowered = event_type.lower()
    if "video" in lowered:
        return "video"
    if "problem" in lowered:
        return "problem"
    if "forum" in lowered or "discussion" in lowered:
        return "social"
    if "completion" in lowered or "complete" in lowered:
        return "completion"
    return "other"


def extract_user_course_features_batch(client: ClickHouseClient,
                                     user_ids: list,
                                     course_ids: list,
                                     horizon_days: int = 7) -> pd.DataFrame:
    """
    Extract behavioral features for multiple users in courses within the prediction horizon.
    This is much more efficient than individual queries.
    """

    if not user_ids or not course_ids:
        return pd.DataFrame()

    pairs = list(dict.fromkeys(zip(user_ids, course_ids)))
    if not pairs:
        return pd.DataFrame()

    pairs_literal = ", ".join(
        f"({_quote_literal(user_id)}, {_quote_literal(course_id)})"
        for user_id, course_id in pairs
    )

    events_df = client.query_df(f"""
        SELECT
            user_id,
            course_id,
            event_time,
            event_type
        FROM {config.events_table}
        WHERE (user_id, course_id) IN ({pairs_literal})
        ORDER BY user_id, course_id, event_time
    """)

    if events_df.empty:
        return events_df

    events_df["event_time"] = pd.to_datetime(events_df["event_time"])
    events_df["event_category"] = events_df["event_type"].apply(_categorize_event)
    events_df["event_date"] = events_df["event_time"].dt.normalize()

    return events_df


def extract_user_course_features(client: ClickHouseClient,
                               user_id: str,
                               course_id: str,
                               horizon_days: int = 7) -> Optional[Dict]:
    """
    Extract behavioral features for a user in a course within the prediction horizon.

    Features include:
    - Activity frequency and regularity
    - Engagement diversity (different event types)
    - Content interaction patterns
    - Temporal behavior patterns
    """

    try:
        events_df = client.query_df(f"""
            SELECT
                event_time,
                event_type
            FROM {config.events_table}
            WHERE user_id = {_quote_literal(user_id)}
              AND course_id = {_quote_literal(course_id)}
            ORDER BY event_time
        """)

        if len(events_df) == 0:
            return None

        events_df["event_time"] = pd.to_datetime(events_df["event_time"])
        events_df["event_category"] = events_df["event_type"].apply(_categorize_event)
        events_df["event_date"] = events_df["event_time"].dt.normalize()

        enrollment_date = events_df["event_time"].min().normalize()

        # Filter to prediction horizon
        horizon_end = (enrollment_date + pd.Timedelta(days=horizon_days)).normalize()
        horizon_events = events_df[events_df["event_date"] <= horizon_end]

        if len(horizon_events) == 0:
            return None

        # Calculate features
        features = {}

        # Basic activity metrics
        features['total_events'] = len(horizon_events)
        features['active_days'] = horizon_events['event_date'].nunique()
        features['avg_events_per_day'] = features['total_events'] / max(features['active_days'], 1)

        # Event type diversity
        event_types = horizon_events['event_type'].value_counts()
        features['unique_event_types'] = len(event_types)
        features['most_common_event_ratio'] = event_types.iloc[0] / features['total_events'] if len(event_types) > 0 else 0

        # Event categories
        categories = horizon_events['event_category'].value_counts()
        for cat in ['video', 'problem', 'social', 'completion', 'other']:
            features[f'{cat}_events'] = categories.get(cat, 0)
            features[f'{cat}_ratio'] = categories.get(cat, 0) / features['total_events']

        # Temporal patterns
        timestamps = horizon_events['event_time'].sort_values()
        activity_span = horizon_events['event_date']
        if len(activity_span) > 0:
            features['activity_span_days'] = (activity_span.max() - activity_span.min()).days + 1
        else:
            features['activity_span_days'] = 1

        features['regularity_score'] = features['active_days'] / max(features['activity_span_days'], 1)

        # Session patterns (assuming sessions are grouped by time gaps > 30 minutes)
        if len(timestamps) > 1:
            time_diffs = timestamps.diff().dt.total_seconds()
            session_breaks = (time_diffs > 1800).sum()  # 30 minutes
            features['num_sessions'] = session_breaks + 1
            features['avg_session_length'] = features['total_events'] / max(features['num_sessions'], 1)
        else:
            features['num_sessions'] = 1
            features['avg_session_length'] = features['total_events']

        # Time of day patterns
        hour_of_day = horizon_events['event_time'].dt.hour
        features['morning_activity'] = ((hour_of_day >= 6) & (hour_of_day < 12)).sum()
        features['afternoon_activity'] = ((hour_of_day >= 12) & (hour_of_day < 18)).sum()
        features['evening_activity'] = ((hour_of_day >= 18) & (hour_of_day < 24)).sum()
        features['night_activity'] = ((hour_of_day >= 0) & (hour_of_day < 6)).sum()

        # Weekend vs weekday
        day_of_week = horizon_events['event_time'].dt.dayofweek
        features['weekend_activity'] = (day_of_week >= 5).sum()
        features['weekday_activity'] = (day_of_week < 5).sum()

        return features

    except Exception as e:
        print(f"Error extracting features for user {user_id}, course {course_id}: {e}")
        return None


def _quote_literal(value: object) -> str:
    """Safely quote string literals for ClickHouse queries."""
    if value is None:
        return "''"
    text = str(value)
    return "'" + text.replace("'", "''") + "'"

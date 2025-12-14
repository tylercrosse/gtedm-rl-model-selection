"""
Data loading utilities for the course completion prediction model.
"""

import pandas as pd
import clickhouse_connect
from typing import List, Tuple, Dict, Optional
from clickhouse_connect.driver.client import Client as ClickHouseClient
from ..config import config


def create_clickhouse_client() -> ClickHouseClient:
    """Create a ClickHouse client connection."""
    try:
        client = clickhouse_connect.get_client(
            host=config.clickhouse_host,
            port=config.clickhouse_port,
            username=config.clickhouse_user,
            password=config.clickhouse_password,
        )
        print("✅ Connected to ClickHouse.")
        return client
    except Exception as exc:
        print(f"❌ Unable to connect to ClickHouse: {exc}")
        raise


def _quote_literal(value: object) -> str:
    """Safely quote string literals for ClickHouse queries."""
    if value is None:
        return "''"
    text = str(value)
    return "'" + text.replace("'", "''") + "'"


def get_course_completion_labels_batch(client: ClickHouseClient,
                                     user_ids: List[str],
                                     course_ids: List[str]) -> Dict[Tuple[str, str], int]:
    """Get completion labels for multiple user-course pairs in one query."""

    pairs = list(dict.fromkeys(zip(user_ids, course_ids)))
    if not pairs:
        return {}

    pairs_literal = ", ".join(
        f"({_quote_literal(user_id)}, {_quote_literal(course_id)})"
        for user_id, course_id in pairs
    )

    result_df = client.query_df(f"""
        SELECT
            user_id,
            course_id,
            max(
                if(
    {config.completion_event_condition}
                    ,
                    1,
                    0
                )
            ) AS completion_flag
        FROM {config.events_table}
        WHERE (user_id, course_id) IN ({pairs_literal})
        GROUP BY user_id, course_id
    """)

    completion_dict = {}
    if not result_df.empty:
        for _, row in result_df.iterrows():
            completion_dict[(row['user_id'], row['course_id'])] = 1 if row['completion_flag'] > 0 else 0

    for pair in pairs:
        completion_dict.setdefault(pair, 0)

    return completion_dict


def prepare_training_data(client: ClickHouseClient,
                         sample_size: int = None,
                         horizon_days: int = None) -> Optional[pd.DataFrame]:
    """
    Prepare training dataset with features and completion labels.

    Args:
        client: ClickHouse client
        sample_size: Number of user-course pairs to sample for training
        horizon_days: Prediction horizon in days
    """

    if sample_size is None:
        sample_size = config.sample_size
    if horizon_days is None:
        horizon_days = config.prediction_horizon_days

    print(f"🔍 Preparing training data with {sample_size} samples")
    print(f"📅 Using {horizon_days}-day prediction horizon")

    desired_positive = max(1, sample_size // 2)
    print(f"🎯 Targeting approximately {desired_positive} positive and {sample_size - desired_positive} negative samples.")

    # Fetch positive examples (completed courses)
    positive_pairs_df = client.query_df(f"""
        SELECT
            user_id,
            course_id,
            MIN(toDate(event_time)) AS enrollment_date,
            MAX(toDate(event_time)) AS last_activity_date,
            COUNT(*) AS total_events,
            COUNT(DISTINCT toDate(event_time)) AS active_days,
            1 AS completion_label
        FROM {config.events_table}
        WHERE user_id != ''
          AND course_id != ''
        GROUP BY user_id, course_id
        HAVING total_events >= 5
           AND MAX(
                if(
    {config.completion_event_condition}
                    ,
                    1,
                    0
                )
            ) = 1
        ORDER BY rand()
        LIMIT {sample_size}
    """)

    available_positive = len(positive_pairs_df)
    if available_positive == 0:
        print("⚠️ No positive completion examples available. Falling back to random sampling.")
        positive_pairs_df = pd.DataFrame(columns=['user_id', 'course_id', 'enrollment_date', 'last_activity_date', 'total_events', 'active_days', 'completion_label'])
        available_positive = 0

    positive_target = min(available_positive, desired_positive)
    if positive_target == 0:
        actual_positive = 0
    else:
        if available_positive > positive_target:
            positive_pairs_df = positive_pairs_df.sample(n=positive_target, random_state=42).reset_index(drop=True)
        else:
            positive_pairs_df = positive_pairs_df.reset_index(drop=True)
        actual_positive = len(positive_pairs_df)

    # Fetch negative examples (no completion)
    remaining_needed = max(0, sample_size - actual_positive)
    if actual_positive == 0:
        negative_target = sample_size
    elif actual_positive < desired_positive:
        negative_target = min(actual_positive, remaining_needed if remaining_needed > 0 else actual_positive)
    else:
        negative_target = remaining_needed

    if negative_target > 0:
        negative_pairs_df = client.query_df(f"""
            SELECT
                user_id,
                course_id,
                MIN(toDate(event_time)) AS enrollment_date,
                MAX(toDate(event_time)) AS last_activity_date,
                COUNT(*) AS total_events,
                COUNT(DISTINCT toDate(event_time)) AS active_days,
                0 AS completion_label
            FROM {config.events_table}
            WHERE user_id != ''
              AND course_id != ''
            GROUP BY user_id, course_id
            HAVING total_events >= 5
               AND MAX(
                    if(
    {config.completion_event_condition}
                        ,
                        1,
                    0
                )
            ) = 0
        ORDER BY rand()
            LIMIT {negative_target}
        """)
    else:
        negative_pairs_df = pd.DataFrame(columns=['user_id', 'course_id', 'enrollment_date', 'last_activity_date', 'total_events', 'active_days', 'completion_label'])

    actual_negative = len(negative_pairs_df)

    if actual_positive == 0 and actual_negative == 0:
        print("❌ Unable to retrieve training samples. Exiting.")
        return None

    if actual_positive < desired_positive and actual_positive > 0:
        print(f"⚠️ Only retrieved {actual_positive} positive samples (target was {desired_positive}). Reducing dataset size to maintain balance.")
    if negative_target > 0 and actual_negative < negative_target:
        print(f"⚠️ Only retrieved {actual_negative} negative samples (target was {negative_target}).")

    user_courses_df = pd.concat([positive_pairs_df, negative_pairs_df], ignore_index=True)
    user_courses_df = user_courses_df.drop_duplicates(subset=['user_id', 'course_id'])
    final_positive = int(user_courses_df.get('completion_label', pd.Series(dtype=int)).sum())
    final_negative = len(user_courses_df) - final_positive
    print(f"📊 Balanced sample assembled: {len(user_courses_df)} pairs ({final_positive} positives / {final_negative} negatives)")
    if len(user_courses_df) < sample_size:
        print(f"ℹ️ Reduced sample size from requested {sample_size} to {len(user_courses_df)} due to limited completion examples.")

    return user_courses_df

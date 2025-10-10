"""
Configuration settings for the course completion prediction model.
"""

import os
from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Configuration class for the course completion prediction model."""

    # Prediction parameters
    prediction_horizon_days: int = 7
    sample_size: int = 10000

    # ClickHouse connection
    clickhouse_host: str = os.getenv("CLICKHOUSE_HOST", "localhost")
    clickhouse_port: int = int(os.getenv("CLICKHOUSE_PORT", "8123"))
    clickhouse_user: str = os.getenv("CLICKHOUSE_USER", "default")
    clickhouse_password: str = os.getenv("CLICKHOUSE_PASSWORD", "your_secure_password")
    events_table: str = "edx_analytics.events"

    # Completion event patterns
    completion_event_condition: str = """
        (
            lowerUTF8(event_type) LIKE '%grade%'
            AND lowerUTF8(event_type) LIKE '%pass%'
        )
        OR event_type IN (
            'edx.course.grade.now_passed',
            'edx.course.grade.passed.first_time'
        )
        OR lowerUTF8(event_type) LIKE '%certificate%'
    """

    # Features to exclude (potential data leakage)
    leaky_features: list = None

    # Model parameters
    test_size: float = 0.2
    random_state: int = 42
    cv_folds: int = 5

    def __post_init__(self):
        if self.leaky_features is None:
            self.leaky_features = ['completion_events', 'completion_ratio']


# Global configuration instance
config = ModelConfig()

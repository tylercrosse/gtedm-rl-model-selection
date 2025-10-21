#!/usr/bin/env python3
"""
Bootstrap ClickHouse for the EDx analytics data lake.

The script will:
1. Ensure the `edx_analytics.events` table exists with a schema that matches the
   raw event payloads (nested JSON is stored as strings for flexibility).
2. Stream parquet files from the Delta Lake export into ClickHouse in manageable
   batches so the import fits comfortably in local memory.
3. Run a small verification query suite so you know the load succeeded.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional

import clickhouse_connect
import pandas as pd
from tqdm import tqdm

DEFAULT_DATA_PATH = "../../../data/silver/events_v2"
DEFAULT_HOST = os.getenv("CLICKHOUSE_HOST", "localhost")
DEFAULT_PORT = int(os.getenv("CLICKHOUSE_PORT", "8123"))
DEFAULT_USERNAME = os.getenv("CLICKHOUSE_USER", "default")
DEFAULT_PASSWORD = os.getenv("CLICKHOUSE_PASSWORD", "your_secure_password")
DEFAULT_BATCH_ROWS = 200_000


@dataclass(frozen=True)
class PartitionInfo:
    year: int
    month: int
    day: int


def iter_parquet_files(root: Path) -> Iterable[Path]:
    """Yield parquet files under the hive-partitioned directory."""
    for path in root.rglob("*.parquet"):
        if "/_delta_log/" in path.as_posix():
            continue
        yield path


def parse_partitions(path: Path) -> PartitionInfo:
    """Extract hive partition values from a parquet path."""
    year = month = day = None
    for part in path.parts:
        if part.startswith("year="):
            year = int(part.split("=", 1)[1])
        elif part.startswith("month="):
            month = int(part.split("=", 1)[1])
        elif part.startswith("day="):
            day = int(part.split("=", 1)[1])
    if year is None or month is None or day is None:
        raise ValueError(f"Could not parse partitions from {path}")
    return PartitionInfo(year, month, day)


def _format_identifier(series: pd.Series) -> pd.Series:
    """
    Convert numeric identifiers (user_id, etc.) to strings without `.0`.
    Falls back to the original string representation when values are not numeric.
    """
    if series is None or series.empty:
        return pd.Series([], dtype="object")

    numeric = pd.to_numeric(series, errors="coerce")
    formatted = (
        numeric.astype("Int64")
        .astype(str)
        .replace("<NA>", "")
        .astype("object")
    )

    fallback_mask = formatted == ""
    if fallback_mask.any():
        fallback_values = series.astype("string").fillna("")
        formatted.loc[fallback_mask] = fallback_values.loc[fallback_mask].astype("object")

    return formatted.fillna("").astype("object")


def _json_dump(value: object) -> str:
    """Serialise nested structs to JSON, guarding against null-like values."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if value is pd.NA:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, default=str)
    return str(value)


def _string_series(frame: pd.DataFrame, column: str, *, default: str = "") -> pd.Series:
    """Return a string series from `frame[column]`, filling missing values."""
    if column in frame.columns:
        return frame[column].astype("string").fillna(default).astype("object")
    return pd.Series([default] * len(frame), index=frame.index, dtype="object")


def transform_parquet_file(path: Path) -> pd.DataFrame:
    """Load and reshape a single parquet file so it matches the ClickHouse schema."""
    partitions = parse_partitions(path)
    df = pd.read_parquet(path)

    if df.empty:
        return pd.DataFrame()

    event_time = pd.to_datetime(df.get("time"), errors="coerce")
    fallback_ts = pd.Timestamp(partitions.year, partitions.month, partitions.day)
    event_time = event_time.fillna(fallback_ts).astype("datetime64[ns]")

    context_series = df.get("context", pd.Series([{}] * len(df), index=df.index))
    context_series = context_series.apply(lambda value: value if isinstance(value, dict) else {})
    context_df = (
        pd.json_normalize(context_series)
        .rename(columns=lambda name: name.replace(".", "_"))
        .reindex(df.index, fill_value=None)
    )

    user_id = _format_identifier(context_df.get("user_id"))
    if user_id.empty:
        user_id = pd.Series([""] * len(df), index=df.index, dtype="object")

    course_id = _string_series(context_df, "course_id")
    org_id = _string_series(context_df, "org_id")
    module_usage_key = _string_series(context_df, "module_usage_key")
    module_display_name = _string_series(context_df, "module_display_name")

    result = pd.DataFrame(
        {
            "event_time": event_time,
            "year": event_time.dt.year.astype("int32"),
            "month": event_time.dt.month.astype("int32"),
            "day": event_time.dt.day.astype("int32"),
            "event_type": _string_series(df, "event_type"),
            "event_source": _string_series(df, "event_source"),
            "user_id": user_id,
            "course_id": course_id,
            "org_id": org_id,
            "module_usage_key": module_usage_key,
            "module_display_name": module_display_name,
            "session": _string_series(df, "session"),
            "page": _string_series(df, "page"),
            "host": _string_series(df, "host"),
            "accept_language": _string_series(df, "accept_language"),
            "agent": _string_series(df, "agent"),
            "context_json": context_series.apply(_json_dump),
            "event_json": df.get("event", pd.Series([""] * len(df), index=df.index)).apply(_json_dump),
        }
    )

    return result


def _insert_batch(client: clickhouse_connect.driver.Client, frames: List[pd.DataFrame]) -> int:
    """Insert a concatenated batch of frames into ClickHouse."""
    if not frames:
        return 0
    batch_df = pd.concat(frames, ignore_index=True)
    client.insert_df("edx_analytics.events", batch_df)
    return len(batch_df)


def create_events_table(client: clickhouse_connect.driver.Client) -> None:
    """Create the ClickHouse events table if it does not already exist."""
    client.command("CREATE DATABASE IF NOT EXISTS edx_analytics")
    client.command(
        """
        CREATE TABLE IF NOT EXISTS edx_analytics.events (
            event_time DateTime64(3) CODEC(DoubleDelta, LZ4),
            year UInt16,
            month UInt8,
            day UInt8,
            event_type LowCardinality(String) CODEC(ZSTD(1)),
            event_source LowCardinality(String) CODEC(ZSTD(1)),
            user_id String CODEC(ZSTD(1)),
            course_id String CODEC(ZSTD(1)),
            org_id String CODEC(ZSTD(1)),
            module_usage_key String CODEC(ZSTD(1)),
            module_display_name String CODEC(ZSTD(1)),
            session String CODEC(ZSTD(1)),
            page String CODEC(ZSTD(1)),
            host String CODEC(ZSTD(1)),
            accept_language String CODEC(ZSTD(1)),
            agent String CODEC(ZSTD(1)),
            context_json String CODEC(ZSTD(1)),
            event_json String CODEC(ZSTD(1)),
            INDEX idx_user_course (user_id, course_id) TYPE bloom_filter(0.01) GRANULARITY 4,
            INDEX idx_event_time (event_time) TYPE minmax GRANULARITY 1
        ) ENGINE = MergeTree()
        PARTITION BY toYYYYMM(event_time)
        ORDER BY (course_id, user_id, event_time, event_type)
        SETTINGS index_granularity = 8192
        """
    )


def load_parquet_data(
    client: clickhouse_connect.driver.Client,
    data_path: Path,
    *,
    batch_rows: int = DEFAULT_BATCH_ROWS,
    truncate: bool = False,
    limit_files: Optional[int] = None,
) -> int:
    """Stream parquet files into ClickHouse and return the number of inserted rows."""
    if truncate:
        client.command("TRUNCATE TABLE IF EXISTS edx_analytics.events")

    files = list(iter_parquet_files(data_path))
    if not files:
        raise FileNotFoundError(f"No parquet files found under {data_path}")

    if limit_files is not None:
        files = files[:limit_files]

    inserted = 0
    buffer: List[pd.DataFrame] = []
    buffer_rows = 0

    for path in tqdm(files, desc="Ingesting parquet files"):
        try:
            transformed = transform_parquet_file(path)
        except Exception as exc:  # noqa: BLE001
            print(f"⚠️  Skipping {path}: {exc}")
            continue

        if transformed.empty:
            continue

        buffer.append(transformed)
        buffer_rows += len(transformed)

        if buffer_rows >= batch_rows:
            inserted += _insert_batch(client, buffer)
            buffer.clear()
            buffer_rows = 0

    if buffer_rows:
        inserted += _insert_batch(client, buffer)

    return inserted


def verify_setup(client: clickhouse_connect.driver.Client) -> None:
    """Run lightweight sanity checks to confirm the ingest succeeded."""
    result = client.query("SELECT COUNT(*) FROM edx_analytics.events")
    total = result.result_rows[0][0]
    print(f"✅ Events table contains {total:,} rows")

    partitions = client.query(
        """
        SELECT
            toYYYYMM(event_time) AS month_bucket,
            COUNT(*) AS records
        FROM edx_analytics.events
        GROUP BY month_bucket
        ORDER BY month_bucket
        LIMIT 6
        """
    )
    print("✅ Sample monthly partitions:")
    for month, count in partitions.result_rows:
        print(f"   • {month}: {count:,} rows")

    sample = client.query(
        """
        SELECT
            course_id,
            COUNT(*) AS events,
            COUNT(DISTINCT user_id) AS unique_users
        FROM edx_analytics.events
        WHERE course_id != ''
        GROUP BY course_id
        ORDER BY events DESC
        LIMIT 5
        """
    )
    print("✅ Example course activity:")
    for course_id, events, users in sample.result_rows:
        print(f"   • {course_id}: {events:,} events across {users:,} users")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Load Delta Lake parquet data into ClickHouse.")
    parser.add_argument("--data-path", default=DEFAULT_DATA_PATH, help="Root directory containing hive-partitioned parquet files.")
    parser.add_argument("--host", default=DEFAULT_HOST, help="ClickHouse host.")
    parser.add_argument("--port", default=DEFAULT_PORT, type=int, help="ClickHouse HTTP port.")
    parser.add_argument("--username", default=DEFAULT_USERNAME, help="ClickHouse username.")
    parser.add_argument("--password", default=DEFAULT_PASSWORD, help="ClickHouse password.")
    parser.add_argument("--batch-rows", default=DEFAULT_BATCH_ROWS, type=int, help="Maximum rows per insert batch.")
    parser.add_argument("--truncate", action="store_true", help="Truncate the destination table before loading.")
    parser.add_argument("--limit-files", type=int, help="Limit the number of parquet files ingested (useful for smoke tests).")
    parser.add_argument("--skip-verify", action="store_true", help="Skip verification queries after the load.")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """Entrypoint."""
    args = parse_args(argv)
    data_path = Path(args.data_path).expanduser().resolve()

    if not data_path.exists():
        print(f"❌ Data directory {data_path} does not exist", file=sys.stderr)
        return 1

    print("🚀 ClickHouse setup for EDx analytics")
    print("=" * 60)
    print(f"📁 Data source: {data_path}")

    try:
        client = clickhouse_connect.get_client(
            host=args.host,
            port=args.port,
            username=args.username,
            password=args.password,
        )
        print(f"✅ Connected to ClickHouse at {args.host}:{args.port}")
    except Exception as exc:  # noqa: BLE001
        print(f"❌ Failed to connect to ClickHouse: {exc}", file=sys.stderr)
        print("   Ensure `docker-compose up -d` completed successfully.", file=sys.stderr)
        return 1

    try:
        create_events_table(client)
        inserted = load_parquet_data(
            client,
            data_path,
            batch_rows=args.batch_rows,
            truncate=args.truncate,
            limit_files=args.limit_files,
        )
        print(f"✅ Loaded {inserted:,} rows into edx_analytics.events")

        if not args.skip_verify:
            verify_setup(client)
    finally:
        client.close()

    print("🎉 ClickHouse is ready for analytics workloads!")
    print("   Next: run `python test_clickhouse_queries.py` to compare performance.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

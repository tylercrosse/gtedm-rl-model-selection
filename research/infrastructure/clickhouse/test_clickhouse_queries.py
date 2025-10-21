#!/usr/bin/env python3
"""
Test script to verify ClickHouse queries work correctly.
Compares ClickHouse performance with DuckDB for your analytical queries.
"""

import clickhouse_connect
import duckdb
from pathlib import Path
import time
import pandas as pd

def create_duckdb_connection():
    """Create DuckDB connection (your existing setup)."""
    con = duckdb.connect(database=":memory:")
    try:
        con.sql("INSTALL delta")
        con.sql("LOAD delta")
        PATH_TO_DATA = "../../../data/silver/events_v2"
        DUCKDB_EVENTS_VIEW = "events_v2_duckdb"
        con.sql(f"""
            CREATE OR REPLACE VIEW {DUCKDB_EVENTS_VIEW} AS
            SELECT *
            FROM delta_scan('{PATH_TO_DATA}')
        """)
        print("✅ DuckDB Delta extension loaded successfully.")
    except Exception:
        DUCKDB_DATA_GLOB = str(Path(PATH_TO_DATA) / "**" / "*.parquet")
        con.sql(f"""
            CREATE OR REPLACE VIEW {DUCKDB_EVENTS_VIEW} AS
            SELECT *
            FROM read_parquet('{DUCKDB_DATA_GLOB}', hive_partitioning=1)
        """)
        print("✅ DuckDB using read_parquet().")
    return con

def test_basic_queries():
    """Test basic ClickHouse queries and compare with DuckDB."""

    print("🔬 Testing ClickHouse vs DuckDB Query Performance")
    print("=" * 60)

    # Initialize connections
    clickhouse_client = clickhouse_connect.get_client(
        host='localhost',
        port=8123,
        username='default',
        password='your_secure_password'
    )

    duckdb_con = create_duckdb_connection()

    DUCKDB_EVENTS_VIEW = "events_v2_duckdb"

    queries = [
        {
            "name": "Count Total Records",
            "clickhouse": "SELECT COUNT(*) as count FROM edx_analytics.events",
            "duckdb": f"SELECT COUNT(*) as count FROM {DUCKDB_EVENTS_VIEW}"
        },
        {
            "name": "User-Course Pairs",
            "clickhouse": """
                SELECT user_id, course_id, COUNT(*) as events
                FROM edx_analytics.events
                WHERE user_id != ''
                GROUP BY user_id, course_id
                ORDER BY events DESC
                LIMIT 10
            """,
            "duckdb": f"""
                SELECT context.user_id as user_id,
                       context.course_id as course_id,
                       COUNT(*) as events
                FROM {DUCKDB_EVENTS_VIEW}
                WHERE context.user_id IS NOT NULL
                  AND context.user_id != ''
                GROUP BY context.user_id, context.course_id
                ORDER BY events DESC
                LIMIT 10
            """
        },
        {
            "name": "Event Types Distribution",
            "clickhouse": """
                SELECT event_type, COUNT(*) as count
                FROM edx_analytics.events
                GROUP BY event_type
                ORDER BY count DESC
                LIMIT 10
            """,
            "duckdb": f"""
                SELECT event_type, COUNT(*) as count
                FROM {DUCKDB_EVENTS_VIEW}
                GROUP BY event_type
                ORDER BY count DESC
                LIMIT 10
            """
        },
        {
            "name": "Time-based Filtering",
            "clickhouse": """
                SELECT COUNT(*) as events_2021
                FROM edx_analytics.events
                WHERE event_time >= '2021-01-01'
                  AND event_time < '2022-01-01'
            """,
            "duckdb": f"""
                SELECT COUNT(*) as events_2021
                FROM {DUCKDB_EVENTS_VIEW}
                WHERE year >= 2021
            """
        }
    ]

    results = []

    for query in queries:
        print(f"\n📊 {query['name']}")
        print("-" * 40)

        # Test ClickHouse
        start_time = time.time()
        try:
            ch_result = clickhouse_client.query(query['clickhouse'])
            ch_time = time.time() - start_time

            if ch_result.result_rows:
                ch_count = ch_result.result_rows[0][0] if len(ch_result.result_rows[0]) > 0 else "N/A"
            else:
                ch_count = "No results"

            print(f"ClickHouse: {ch_time:.3f}s - {ch_count}")
        except Exception as e:
            print(f"ClickHouse: ERROR - {e}")
            ch_time = float('inf')

        # Test DuckDB
        start_time = time.time()
        try:
            duck_result = duckdb_con.sql(query['duckdb']).df()
            duck_time = time.time() - start_time

            if not duck_result.empty and len(duck_result.columns) > 0:
                duck_count = duck_result.iloc[0, 0] if pd.notna(duck_result.iloc[0, 0]) else "N/A"
            else:
                duck_count = "No results"

            print(f"DuckDB:     {duck_time:.3f}s - {duck_count}")
        except Exception as e:
            print(f"DuckDB:     ERROR - {e}")
            duck_time = float('inf')

        # Calculate speedup
        if ch_time != float('inf') and duck_time != float('inf') and duck_time > 0:
            speedup = duck_time / ch_time
            results.append({
                'query': query['name'],
                'clickhouse_time': ch_time,
                'duckdb_time': duck_time,
                'speedup': speedup
            })
            print(f"🚀 Speedup: {speedup:.1f}x faster")
        else:
            print("❌ Could not calculate speedup")

    # Summary
    print("\n" + "=" * 60)
    print("📈 PERFORMANCE SUMMARY")
    print("=" * 60)

    if results:
        avg_speedup = sum(r['speedup'] for r in results) / len(results)
        print(f"Average speedup: {avg_speedup:.1f}x faster")

        print("\nDetailed results:")
        for result in results:
            print(f"  {result['query']}: {result['speedup']:.1f}x ({result['duckdb_time']:.3f}s → {result['clickhouse_time']:.3f}s)")
    else:
        print("❌ No successful comparisons")

    # Close connections
    clickhouse_client.close()
    duckdb_con.close()

    print("\n✅ Query testing completed!")

def test_course_completion_queries():
    """Test queries specific to course completion prediction."""

    print("\n🎓 Testing Course Completion Prediction Queries")
    print("=" * 50)

    clickhouse_client = clickhouse_connect.get_client(
        host='localhost',
        port=8123,
        username='default',
        password='your_secure_password'
    )

    # Test completion label query
    print("Testing completion detection...")
    start_time = time.time()

    completion_query = """
    SELECT
        user_id,
        course_id,
        COUNT(*) as completion_events
    FROM edx_analytics.events
    WHERE event_type LIKE '%completion%'
       OR event_type LIKE '%complete%'
    GROUP BY user_id, course_id
    """

    try:
        result = clickhouse_client.query(completion_query)
        ch_time = time.time() - start_time

        print(f"✅ Found {len(result.result_rows)} completion records in {ch_time:.3f}s")
    except Exception as e:
        print(f"❌ Error: {e}")

    # Test feature extraction query (sample for one user-course pair)
    print("\nTesting feature extraction...")
    start_time = time.time()

    # Get a sample user-course pair
    sample_pair_query = """
    SELECT user_id, course_id
    FROM edx_analytics.events
    WHERE user_id != '' AND course_id != ''
    LIMIT 1
    """

    sample_result = clickhouse_client.query(sample_pair_query)
    if sample_result.result_rows:
        sample_user = sample_result.result_rows[0][0]
        sample_course = sample_result.result_rows[0][1]

        feature_query = f"""
        SELECT
            COUNT(*) as total_events,
            COUNT(DISTINCT toDate(event_time)) as active_days,
            COUNT(DISTINCT event_type) as unique_event_types,
            MIN(event_time) as first_event,
            MAX(event_time) as last_event
        FROM edx_analytics.events
        WHERE user_id = '{sample_user}'
          AND course_id = '{sample_course}'
          AND event_time >= '2021-01-01'  -- 7-day prediction horizon
        """

        try:
            feature_result = clickhouse_client.query(feature_query)
            ch_time = time.time() - start_time

            if feature_result.result_rows:
                features = feature_result.result_rows[0]
                print(f"✅ Sample user {sample_user[:8]}...: {features[0]} events, {features[1]} days in {ch_time:.3f}s")
        except Exception as e:
            print(f"❌ Feature extraction error: {e}")

    clickhouse_client.close()

if __name__ == "__main__":
    test_basic_queries()
    test_course_completion_queries()

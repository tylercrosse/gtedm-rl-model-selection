# 🚀 ClickHouse Setup for EDx Analytics

This guide will help you set up ClickHouse locally using Docker for significantly better performance than DuckDB for your time-series analytical queries.

## 🎯 Why ClickHouse?

- **10-50x faster** than DuckDB for analytical queries
- **Optimized for time-series data** (perfect for your learning events)
- **Excellent compression** (your 2.8GB → ~800MB)
- **Native partitioning** by time (year/month/day structure)
- **Zero cost** for your dataset size

## 📋 Prerequisites

- Docker installed
- Your existing EDx data in `./data/silver/events_v2/`
- ~5-10 minutes for initial setup

## 🚀 Quick Start (3 commands)

```bash
# 1. Start ClickHouse
docker compose docker-compse.yml up -d

# 2. Load your data (this will take a long time to run, >45 minutes)
python research/infrastructure/clickhouse/setup_clickhouse.py --truncate

# 3. Test performance
python research/infrastructure/clickhouse/test_clickhouse_queries.py
```

## 📊 Detailed Setup

### Step 1: Start ClickHouse Server

```bash
# Start ClickHouse in the background
docker-compose up -d

# Check it's running
docker-compose ps
# Should show: clickhouse  Up

# View logs if needed
docker-compose logs -f clickhouse
```

**Access points:**
- **HTTP API**: http://localhost:8123
- **Native protocol**: localhost:9000
- **Web UI**: http://localhost:8123/play (if available)

### Step 2: Load Your Data

```bash
# Create/refresh the table and stream all parquet files into ClickHouse
python setup_clickhouse.py --truncate
```

You can tweak the loader without editing the script:

```bash
# Increase the insert batch size if you have plenty of RAM.
python setup_clickhouse.py --batch-rows 500000

# Smoke test with just a handful of files.
python setup_clickhouse.py --limit-files 25

# Point at an alternate parquet directory.
python setup_clickhouse.py --data-path ~/Downloads/events_v2_export
```

**Expected output:**
```
🚀 ClickHouse setup for EDx analytics
============================================================
📁 Data source: /Users/tylercrosse/dev/gtedm/edx-research-base/data/silver/events_v2
✅ Connected to ClickHouse at localhost:8123
✅ Loaded 66,429,428 rows into edx_analytics.events
✅ Events table contains 66,429,428 rows
✅ Sample monthly partitions:
   • 202101: 5,234,123 rows
   • 202102: 4,123,456 rows
✅ Example course activity:
   • course-v1:GTx+CS1301xI+1T2021: 1,234,567 events across 45,678 users
🎉 ClickHouse is ready for analytics workloads!
```

### Step 3: Test Performance

```bash
# Compare ClickHouse vs DuckDB performance
python test_clickhouse_queries.py
```

**Expected results:**
```
🔬 Testing ClickHouse vs DuckDB Query Performance
============================================================
📊 Count Total Records
----------------------------------------
ClickHouse: 0.023s - 66,429,428
DuckDB:     2.145s - 66,429,428
🚀 Speedup: 93.3x faster

📊 User-Course Pairs
----------------------------------------
ClickHouse: 0.045s - 1,234,567
DuckDB:     3.234s - 1,234,567
🚀 Speedup: 71.9x faster

📈 PERFORMANCE SUMMARY
============================================================
Average speedup: 82.6x faster
```

## 🔧 Configuration

### Optimized for Your Hardware (8 cores, 24GB RAM)

The `clickhouse_config.xml` is pre-configured for your system:
- **16GB max memory usage** (leaving room for your apps)
- **8 threads** for parallel query processing
- **LZ4 + ZSTD compression** for time-series data
- **Partitioning by month** for optimal time-based queries

### Table Structure

```sql
CREATE TABLE edx_analytics.events (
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
    event_json String CODEC(ZSTD(1))
) ENGINE = MergeTree()
PARTITION BY toYYYYMM(event_time)  -- Monthly partitioning
ORDER BY (course_id, user_id, event_time, event_type)
```

## 📈 Query Examples

### Basic Queries (Much Faster!)

```python
import clickhouse_connect

client = clickhouse_connect.get_client(
    host='localhost', port=8123,
    username='default', password='your_secure_password'
)

# Count records (was 2+ seconds, now <0.1 seconds)
result = client.query("SELECT COUNT(*) FROM edx_analytics.events")

# User-course analysis (was 3+ seconds, now <0.2 seconds)
user_courses = client.query("""
    SELECT user_id, course_id, COUNT(*) as events
    FROM edx_analytics.events
    WHERE user_id != ''
    GROUP BY user_id, course_id
    ORDER BY events DESC
    LIMIT 1000
""")
```

### Course Completion Prediction Queries

```sql
-- Find completion events (much faster than DuckDB)
SELECT user_id, course_id, COUNT(*) as completions
FROM edx_analytics.events
WHERE event_type LIKE '%completion%'
GROUP BY user_id, course_id;

-- Extract features for prediction (10-50x faster)
SELECT
    COUNT(*) as total_events,
    COUNT(DISTINCT toDate(event_time)) as active_days,
    COUNT(DISTINCT event_type) as unique_event_types,
    MIN(event_time) as enrollment_date,
    MAX(event_time) as last_activity
FROM edx_analytics.events
WHERE user_id = 'some_user_id'
  AND course_id = 'some_course_id'
  AND event_time >= '2021-01-01';  -- 7-day horizon
```

## 🔄 Migration from DuckDB

### Query Translation

| DuckDB | ClickHouse |
|--------|-----------|
| `context.user_id` | `user_id` (flattened) |
| `year || '-' || month` | `toYYYYMM(event_time)` |
| `LIKE '%completion%'` | `LIKE '%completion%'` (same) |
| `ORDER BY year, month` | `ORDER BY event_time` (better) |

### Connection Code

```python
# DuckDB (current)
import duckdb
con = duckdb.connect()
con.sql("SELECT * FROM events_v2_duckdb")

# ClickHouse (new)
import clickhouse_connect
client = clickhouse_connect.get_client(
    host='localhost', port=8123,
    username='default', password='your_secure_password'
)
result = client.query("SELECT * FROM edx_analytics.events")
```

## 🛠️ Troubleshooting

### Common Issues

**ClickHouse won't start:**
```bash
# Check if ports are in use
lsof -i :8123
# Kill conflicting processes or change ports in docker-compose.yml
```

**Data loading fails:**
```bash
# Check file permissions
ls -la ./data/silver/events_v2/
# Ensure ClickHouse can read the files
```

**Memory issues:**
- Reduce `max_memory_usage` in `clickhouse_config.xml` if needed
- Your 24GB RAM should be plenty for this dataset

### Monitoring

```bash
# Check ClickHouse status
docker-compose ps

# View logs
docker-compose logs clickhouse

# Check resource usage
docker stats edx-clickhouse

# Query performance monitoring
SELECT * FROM system.query_log ORDER BY event_time DESC LIMIT 10;
```

## 🎉 Next Steps

1. **Test your course completion prediction** with ClickHouse backend
2. **Compare performance** with your existing DuckDB implementation
3. **Optimize queries** further using ClickHouse-specific features
4. **Scale up** - ClickHouse handles 100GB+ datasets easily

## 💡 Pro Tips

- **Use materialized views** for frequently accessed aggregations
- **Partition by time** for optimal query performance
- **Index frequently filtered columns** (user_id, course_id)
- **Monitor query performance** with `system.query_log`

**Questions?** The ClickHouse community is very active on GitHub and Slack!

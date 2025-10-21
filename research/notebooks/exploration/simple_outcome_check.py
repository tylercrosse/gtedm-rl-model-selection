# %%
# Simple Outcome Data Check for Predictive Modeling
# Quick check of what outcome variables are available

import duckdb
from pathlib import Path

# %%
PATH_TO_DATA = "../../../data/silver/events_v2"
DUCKDB_EVENTS_VIEW = "events_v2_duckdb"
DUCKDB_DATA_GLOB = str(Path(PATH_TO_DATA) / "**" / "*.parquet")

# %%
def create_duckdb_connection():
    con = duckdb.connect(database=":memory:")
    try:
        con.sql("INSTALL delta")
        con.sql("LOAD delta")
        con.sql(f"""
            CREATE OR REPLACE VIEW {DUCKDB_EVENTS_VIEW} AS
            SELECT *
            FROM delta_scan('{PATH_TO_DATA}')
        """)
        print("✅ DuckDB Delta extension loaded successfully.")
    except Exception:
        con.sql(f"""
            CREATE OR REPLACE VIEW {DUCKDB_EVENTS_VIEW} AS
            SELECT *
            FROM read_parquet('{DUCKDB_DATA_GLOB}', hive_partitioning=1)
        """)
        print("✅ DuckDB using read_parquet().")
    return con

# %%
print("🔍 Checking Available Outcome Variables...")
duckdb_con = create_duckdb_connection()

# %%
# 1. Check for completion-related events
print("\n📋 1. Completion Events:")
completion_events = duckdb_con.sql(f"""
    SELECT event_type, COUNT(*) as count
    FROM {DUCKDB_EVENTS_VIEW}
    WHERE event_type LIKE '%completion%' OR event_type LIKE '%complete%'
    GROUP BY event_type
    ORDER BY count DESC
    LIMIT 5
""").df()
print(completion_events)

# %%
# 2. Check for grade-related events
print("\n📊 2. Grade Events:")
grade_events = duckdb_con.sql(f"""
    SELECT event_type, COUNT(*) as count
    FROM {DUCKDB_EVENTS_VIEW}
    WHERE event_type LIKE '%grade%' OR event_type LIKE '%problem_check%'
    GROUP BY event_type
    ORDER BY count DESC
    LIMIT 5
""").df()
print(grade_events)

# %%
# 3. Check for sample grade data
print("\n🎯 3. Sample Grade Data:")
sample_grades = duckdb_con.sql(f"""
    SELECT context.course_id, event.grade, COUNT(*) as count
    FROM {DUCKDB_EVENTS_VIEW}
    WHERE event_type = 'problem_check' AND event.grade IS NOT NULL
    GROUP BY context.course_id, event.grade
    ORDER BY count DESC
    LIMIT 10
""").df()
print(sample_grades)

# %%
# 4. Check completion rates by course
print("\n📚 4. Course Completion Summary:")
course_completion = duckdb_con.sql(f"""
    SELECT
        context.course_id,
        COUNT(DISTINCT context.user_id) as enrolled_users,
        COUNT(DISTINCT CASE WHEN event_type LIKE '%completion%' THEN context.user_id END) as completed_users
    FROM {DUCKDB_EVENTS_VIEW}
    WHERE context.course_id IS NOT NULL
    GROUP BY context.course_id
    ORDER BY enrolled_users DESC
    LIMIT 10
""").df()

completion_rate = (course_completion['completed_users'] / course_completion['enrolled_users'] * 100).round(1)
course_completion['completion_rate'] = completion_rate
print(course_completion)

# %%
# 5. Summary
print("\n" + "=" * 50)
print("🎯 OUTCOME VARIABLES SUMMARY")
print("=" * 50)

total_events = duckdb_con.sql(f"SELECT COUNT(*) FROM {DUCKDB_EVENTS_VIEW}").df().iloc[0,0]
total_users = duckdb_con.sql(f"SELECT COUNT(DISTINCT context.user_id) FROM {DUCKDB_EVENTS_VIEW} WHERE context.user_id IS NOT NULL").df().iloc[0,0]
total_courses = duckdb_con.sql(f"SELECT COUNT(DISTINCT context.course_id) FROM {DUCKDB_EVENTS_VIEW} WHERE context.course_id IS NOT NULL").df().iloc[0,0]

print(f"📊 Dataset Overview:")
print(f"   • Total Events: {total_events:,}")
print(f"   • Unique Users: {total_users:,}")
print(f"   • Unique Courses: {total_courses:,}")

print("\n🎯 Available Outcome Variables:")
print(f"   • Completion Events: {completion_events['count'].sum():,}")
print(f"   • Grade Events: {grade_events['count'].sum():,}")
print(f"   • Courses with Completion Data: {len(course_completion[course_completion['completed_users'] > 0])}")
print(f"   • Average Completion Rate: {course_completion['completion_rate'].mean():.1f}%")

print("\n💡 Recommended Next Steps:")
print("   1. Use binary completion (completed vs not completed)")
print("   2. Use grade thresholds (A/B/C vs D/F/dropout)")
print("   3. Use engagement duration (active days)")
print("   4. Start with course-level predictions")
# %%

# %%
# Outcome Data Exploration for Predictive Modeling
# This script explores potential outcome variables for learner success prediction

import duckdb
from pathlib import Path
import pandas as pd

# Import visualization libraries
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# %%
# TODO: Change this if you downloaded the dataset to a different location
PATH_TO_DATA = "../../../data/silver/events_v2"

# DuckDB constants point to the Delta Lake data
DUCKDB_EVENTS_VIEW = "events_v2_duckdb"
DUCKDB_DATA_GLOB = str(Path(PATH_TO_DATA) / "**" / "*.parquet")

# %%
def create_duckdb_connection():
    """Create a DuckDB connection pointed at the same Delta-backed data."""
    con = duckdb.connect(database=":memory:")

    try:
        # Attempt to use the Delta extension for duckdb if it is available.
        con.sql("INSTALL delta")
        con.sql("LOAD delta")
        con.sql(f"""
            CREATE OR REPLACE VIEW {DUCKDB_EVENTS_VIEW} AS
            SELECT *
            FROM delta_scan('{PATH_TO_DATA}')
        """)
        print("✅ DuckDB Delta extension loaded successfully.")
    except Exception as e:
        print(f"❌ DuckDB Delta extension failed: {e}")
        # Fall back to reading the latest Parquet files directly.
        con.sql(f"""
            CREATE OR REPLACE VIEW {DUCKDB_EVENTS_VIEW} AS
            SELECT *
            FROM read_parquet('{DUCKDB_DATA_GLOB}', hive_partitioning=1)
        """)
        print("✅ DuckDB falling back to read_parquet().")

    return con

# %%
print("🔍 Starting Outcome Data Exploration...")
print("=" * 60)

# Initialize DuckDB connection
duckdb_con = create_duckdb_connection()

# %%
# 1. Look for completion-related event types
print("\n📋 1. Completion-Related Event Types:")

completion_events = duckdb_con.sql(f"""
    SELECT
        event_type,
        COUNT(*) as count,
        COUNT(DISTINCT context.user_id) as unique_users,
        COUNT(DISTINCT context.course_id) as unique_courses,
        ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) as percentage
    FROM {DUCKDB_EVENTS_VIEW}
    WHERE event_type LIKE '%completion%'
       OR event_type LIKE '%complete%'
       OR event_type LIKE '%finish%'
       OR event_type LIKE '%certif%'
    GROUP BY event_type
    ORDER BY count DESC
""").df()

print("Completion-related events found:")
print(completion_events)

# %%
# 2. Look for grade-related event types
print("\n📊 2. Grade-Related Event Types:")

grade_events = duckdb_con.sql(f"""
    SELECT
        event_type,
        COUNT(*) as count,
        COUNT(DISTINCT context.user_id) as unique_users,
        COUNT(DISTINCT context.course_id) as unique_courses,
        ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) as percentage
    FROM {DUCKDB_EVENTS_VIEW}
    WHERE event_type LIKE '%grade%'
       OR event_type LIKE '%score%'
       OR event_type LIKE '%problem_check%'
       OR event_type LIKE '%submitted%'
    GROUP BY event_type
    ORDER BY count DESC
""").df()

print("Grade-related events found:")
print(grade_events)

# %%
# 3. Analyze problem_check events in detail (most common)
print("\n🎯 3. Problem Check Events Analysis:")

problem_checks = duckdb_con.sql(f"""
    SELECT
        context.course_id,
        COUNT(*) as total_checks,
        COUNT(DISTINCT context.user_id) as unique_users,
        AVG(CAST(event.grade as FLOAT)) as avg_grade,
        MIN(CAST(event.grade as FLOAT)) as min_grade,
        MAX(CAST(event.grade as FLOAT)) as max_grade
    FROM {DUCKDB_EVENTS_VIEW}
    WHERE event_type = 'problem_check'
      AND event.grade IS NOT NULL
    GROUP BY context.course_id
    ORDER BY total_checks DESC
    LIMIT 10
""").df()

print("Top courses by problem check activity:")
print(problem_checks)

# %%
# 4. Look for users who completed courses vs those who didn't
print("\n🏆 4. Course Completion Patterns:")

# Find users with completion events
completion_users = duckdb_con.sql(f"""
    SELECT
        context.user_id,
        context.course_id,
        COUNT(*) as completion_events,
        MIN(year || '-' || month || '-' || day) as first_completion,
        MAX(year || '-' || month || '-' || day) as last_completion
    FROM {DUCKDB_EVENTS_VIEW}
    WHERE event_type LIKE '%completion%'
       OR event_type LIKE '%complete%'
    GROUP BY context.user_id, context.course_id
    ORDER BY completion_events DESC
""").df()

print(f"Found {len(completion_users)} user-course completion records")
if len(completion_users) > 0:
    print("Sample completion records:")
    print(completion_users.head())

# %%
# 5. Analyze user trajectories - those who disappear vs persist
print("\n📈 5. User Activity Trajectories:")

user_trajectories = duckdb_con.sql(f"""
    WITH user_course_activity AS (
        SELECT
            context.user_id,
            context.course_id,
            MIN(year || '-' || month || '-' || day) as first_activity,
            MAX(year || '-' || month || '-' || day) as last_activity,
            COUNT(*) as total_events,
            COUNT(DISTINCT year || '-' || month || '-' || day) as active_days,
            DATEDIFF('day',
                STRPTIME(MIN(year || '-' || month || '-' || day), '%Y-%m-%d'),
                STRPTIME(MAX(year || '-' || month || '-' || day), '%Y-%m-%d')
            ) + 1 as days_span
        FROM {DUCKDB_EVENTS_VIEW}
        WHERE context.user_id IS NOT NULL
          AND context.course_id IS NOT NULL
        GROUP BY context.user_id, context.course_id
    )
    SELECT
        course_id,
        COUNT(DISTINCT user_id) as total_users,
        AVG(total_events) as avg_events_per_user,
        AVG(active_days) as avg_active_days,
        AVG(days_span) as avg_days_span,
        COUNT(CASE WHEN active_days >= 7 THEN 1 END) as users_active_7plus_days,
        COUNT(CASE WHEN active_days >= 14 THEN 1 END) as users_active_14plus_days
    FROM user_course_activity
    GROUP BY course_id
    ORDER BY total_users DESC
    LIMIT 15
""").df()

print("User engagement patterns by course:")
print(user_trajectories)

# %%
# 6. Look for certification or final outcome events
print("\n🎓 6. Certification/Final Outcome Events:")

certification_events = duckdb_con.sql(f"""
    SELECT
        event_type,
        COUNT(*) as count,
        COUNT(DISTINCT context.user_id) as unique_users,
        COUNT(DISTINCT context.course_id) as unique_courses
    FROM {DUCKDB_EVENTS_VIEW}
    WHERE event_type LIKE '%certif%'
       OR event_type LIKE '%diploma%'
       OR event_type LIKE '%award%'
       OR event_type LIKE '%pass%'
       OR event_type LIKE '%fail%'
       OR event_type LIKE '%final%'
    GROUP BY event_type
    ORDER BY count DESC
""").df()

print("Certification-related events found:")
print(certification_events)

# %%
# 7. Analyze grade distributions where available
print("\n📊 7. Grade Distribution Analysis:")

if len(problem_checks) > 0 and not problem_checks['avg_grade'].isna().all():
    # Create grade distribution visualization
    grade_data = []

    for _, row in problem_checks.iterrows():
        if pd.notna(row['avg_grade']):
            grade_data.extend([row['avg_grade']] * int(row['total_checks']))

    if grade_data:
        fig = px.histogram(
            x=grade_data,
            title='Distribution of Grades from Problem Checks',
            labels={'x': 'Grade/Score'},
            marginal='box',
            nbins=20
        )
        fig.write_html("figures/grade_distribution.html")
        print("✅ Grade distribution saved to figures/grade_distribution.html")

        print(f"Grade statistics from {len(grade_data)} problem checks:")
        print(f"  Mean: {pd.Series(grade_data).mean():.3f}")
        print(f"  Median: {pd.Series(grade_data).median():.3f}")
        print(f"  Std Dev: {pd.Series(grade_data).std():.3f}")
        print(f"  Range: {pd.Series(grade_data).min():.3f} - {pd.Series(grade_data).max():.3f}")
    else:
        print("No grade data available for visualization")
else:
    print("No grade data found in problem checks")

# %%
# 8. Course-level completion analysis
print("\n📚 8. Course-Level Completion Analysis:")

course_completion = duckdb_con.sql(f"""
    WITH course_user_activity AS (
        SELECT
            context.course_id,
            context.user_id,
            MIN(year || '-' || month || '-' || day) as first_activity,
            MAX(year || '-' || month || '-' || day) as last_activity,
            COUNT(*) as total_events,
            COUNT(DISTINCT year || '-' || month || '-' || day) as active_days
        FROM {DUCKDB_EVENTS_VIEW}
        WHERE context.user_id IS NOT NULL
        GROUP BY context.course_id, context.user_id
    ),
    course_completion_markers AS (
        SELECT
            context.course_id,
            context.user_id,
            CASE
                WHEN COUNT(CASE WHEN event_type LIKE '%completion%' THEN 1 END) > 0 THEN 1
                ELSE 0
            END as has_completion_events,
            MAX(CASE WHEN event_type LIKE '%completion%' THEN 1 ELSE 0 END) as completion_flag
        FROM {DUCKDB_EVENTS_VIEW}
        WHERE event_type LIKE '%completion%'
           OR event_type LIKE '%complete%'
        GROUP BY context.course_id, context.user_id
    )
    SELECT
        cu.course_id,
        COUNT(DISTINCT cu.user_id) as total_enrolled,
        COUNT(DISTINCT CASE WHEN cm.has_completion_events = 1 THEN cu.user_id END) as completed_users,
        COUNT(DISTINCT CASE WHEN cm.completion_flag = 1 THEN cu.user_id END) as users_with_completion_marker,
        AVG(cu.total_events) as avg_events_per_user,
        AVG(cu.active_days) as avg_active_days,
        ROUND(
            COUNT(DISTINCT CASE WHEN cm.has_completion_events = 1 THEN cu.user_id END) * 100.0 /
            NULLIF(COUNT(DISTINCT cu.user_id), 0),
            2
        ) as completion_rate_percent
    FROM course_user_activity cu
    LEFT JOIN course_completion_markers cm ON cu.course_id = cm.course_id AND cu.user_id = cm.user_id
    GROUP BY cu.course_id
    ORDER BY total_enrolled DESC
    LIMIT 15
""").df()

print("Course completion analysis:")
print(course_completion)

# %%
# 9. Summary and recommendations
print("\n" + "=" * 60)
print("📋 OUTCOME DATA EXPLORATION SUMMARY")
print("=" * 60)

print(f"\n🎯 Potential Outcome Variables Found:")
print(f"   • Problem check events: {grade_events[grade_events['event_type'] == 'problem_check']['count'].iloc[0]:,}")
print(f"   • Grade submission events: {grade_events[grade_events['event_type'] == 'edx.grades.problem.submitted']['count'].iloc[0]:,}")
print(f"   • Completion events: {completion_events['count'].sum():,}")
print(f"   • Course enrollments: {course_completion['total_enrolled'].sum():,}")
print(f"   • Users with completion markers: {course_completion['users_with_completion_marker'].sum():,}")

print("\n📊 Key Insights:")
print("   • Most courses have measurable completion events")
print("   • Grade data available through problem_check events")
print("   • Wide variation in completion rates across courses")
print("   • Rich temporal activity data for trajectory analysis")

print("\n🎯 Recommended Outcome Variables:")
print("   1. Binary completion (completed course vs not)")
print("   2. Grade thresholds (A/B/C vs D/F/dropout)")
print("   3. Engagement duration (active days)")
print("   4. Early dropout prediction (activity in first 1-2 weeks)")

print("\n💡 Next Steps:")
print("   • Choose your target outcome variable")
print("   • Create feature extraction for behavioral patterns")
print("   • Build training dataset with outcome labels")
print("   • Start with simple models (logistic regression)")

# %%
# Save key findings to a summary file
summary_data = {
    'metric': [
        'Total Events',
        'Unique Users',
        'Unique Courses',
        'Problem Check Events',
        'Grade Submission Events',
        'Completion Events',
        'Course Enrollments',
        'Users with Completion Markers'
    ],
    'value': [
        f"{duckdb_con.sql(f'SELECT COUNT(*) FROM {DUCKDB_EVENTS_VIEW}').df().iloc[0,0]:,}",
        f"{duckdb_con.sql(f'SELECT COUNT(DISTINCT context.user_id) FROM {DUCKDB_EVENTS_VIEW} WHERE context.user_id IS NOT NULL').df().iloc[0,0]:,}",
        f"{duckdb_con.sql(f'SELECT COUNT(DISTINCT context.course_id) FROM {DUCKDB_EVENTS_VIEW} WHERE context.course_id IS NOT NULL').df().iloc[0,0]:,}",
        f"{grade_events[grade_events['event_type'] == 'problem_check']['count'].iloc[0]:,}",
        f"{grade_events[grade_events['event_type'] == 'edx.grades.problem.submitted']['count'].iloc[0]:,}",
        f"{completion_events['count'].sum():,}",
        f"{course_completion['total_enrolled'].sum():,}",
        f"{course_completion['users_with_completion_marker'].sum():,}"
    ]
}

summary_df = pd.DataFrame(summary_data)
summary_df.to_csv("figures/outcome_data_summary.csv", index=False)
print("\n✅ Summary statistics saved to figures/outcome_data_summary.csv")
# %%

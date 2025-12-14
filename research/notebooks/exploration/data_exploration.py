# %%
import duckdb
from pathlib import Path
import pandas as pd

# Import visualization libraries
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings

warnings.filterwarnings("ignore")

# Set up plotting style
plt.style.use("ggplot")
sns.set_palette("husl")

# Standard Figure Sizes
FIGSIZE_1COL = (3.3, 2.5)
FIGSIZE_1COL_TALL = (3.3, 3.5)
FIGSIZE_2COL = (7.0, 3.5)
FIGSIZE_2COL_TALL = (7.0, 5.0)

# Standard Font Sizes
RCPARAMS_1COL = {
    "font.size": 16,
    "axes.titlesize": 18,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "figure.titlesize": 20,
}
RCPARAMS_2COL = {
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 16,
}

plt.rcParams.update(RCPARAMS_2COL)

# %%
# TODO: Change this if you downloaded the dataset to a different location
# NOTE: PLEASE DOWNLOAD AND USE THE events_v2 TABLE ONLY. DO NOT USE events.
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
print("🔌 Initializing DuckDB connection...")
duckdb_con = create_duckdb_connection()

# %%
print("🚀 Starting Data Exploration and Visualization...")
print("=" * 60)

# %%
# Sample a small subset of data for exploration
print("📊 Sampling data for initial exploration...")
sample_df = duckdb_con.sql(f"""
    SELECT *
    FROM {DUCKDB_EVENTS_VIEW}
    USING SAMPLE 0.01% (reservoir)
    LIMIT 5000
""").df()

print(f"Sample data shape: {sample_df.shape}")
print(f"\nSample data columns:")
for i, col in enumerate(sample_df.columns):
    print(f"{i + 1:2d}. {col}")

# %%
# Analyze event types distribution
print("\n📈 Analyzing event type distribution...")
event_type_counts = duckdb_con.sql(f"""
    SELECT
        event_type,
        COUNT(*) as count,
        ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) as percentage
    FROM {DUCKDB_EVENTS_VIEW}
    GROUP BY event_type
    ORDER BY count DESC
    LIMIT 15
""").df()

print("Top 15 Event Types:")
print(event_type_counts)

# %%
# Create visualization for event types
print("📊 Creating event types visualization...")
fig = px.bar(
    event_type_counts.head(10),
    x="event_type",
    y="count",
    title="Top 10 Most Common Event Types",
    labels={"count": "Number of Events", "event_type": "Event Type"},
)
fig.update_layout(xaxis_tickangle=-45)
fig.write_html("figures/event_types_viz.html")
print("✅ Event types visualization saved to figures/event_types_viz.html")

# %%
# Quick temporal analysis - events over time (monthly)
print("\n📅 Analyzing temporal patterns...")
monthly_events = duckdb_con.sql(f"""
    SELECT
        year,
        month,
        COUNT(*) as event_count,
        COUNT(DISTINCT context.course_id) as unique_courses,
        COUNT(DISTINCT context.user_id) as unique_users
    FROM {DUCKDB_EVENTS_VIEW}
    WHERE context.user_id IS NOT NULL
    GROUP BY year, month
    ORDER BY year, month
""").df()

monthly_events["date"] = pd.to_datetime(
    monthly_events["year"].astype(str)
    + "-"
    + monthly_events["month"].astype(str)
    + "-01"
)

print("Monthly event summary:")
print(monthly_events.head(10))

# %%
# Create monthly trends plot
print("📊 Creating monthly trends visualization...")
fig = make_subplots(specs=[[{"secondary_y": True}]])

fig.add_trace(
    go.Bar(
        x=monthly_events["date"],
        y=monthly_events["event_count"],
        name="Events",
        marker_color="lightblue",
    ),
    secondary_y=False,
)

fig.add_trace(
    go.Line(
        x=monthly_events["date"],
        y=monthly_events["unique_users"],
        name="Unique Users",
        marker_color="red",
    ),
    secondary_y=True,
)

fig.update_layout(
    title="Monthly Trends: Events and Unique Users",
    xaxis_title="Month",
    hovermode="x unified",
)
fig.update_yaxes(title_text="Event Count", secondary_y=False)
fig.update_yaxes(title_text="Unique Users", secondary_y=True)
fig.write_html("figures/monthly_trends_viz.html")
print("✅ Monthly trends visualization saved to figures/monthly_trends_viz.html")

# %%
# Course popularity analysis (top 20)
print("\n🎓 Analyzing course popularity...")
course_stats = duckdb_con.sql(f"""
    SELECT
        context.course_id as course_id,
        COUNT(*) as total_events,
        COUNT(DISTINCT context.user_id) as unique_users,
        MIN(year || '-' || month || '-' || day) as first_activity,
        MAX(year || '-' || month || '-' || day) as last_activity
    FROM {DUCKDB_EVENTS_VIEW}
    WHERE context.course_id IS NOT NULL
    GROUP BY context.course_id
    ORDER BY total_events DESC
    LIMIT 20
""").df()

print("Top 20 Most Active Courses:")
print(course_stats.head(10))

# %%
# Course popularity visualization
print("📊 Creating course activity visualization...")
fig = px.scatter(
    course_stats,
    x="unique_users",
    y="total_events",
    size="unique_users",
    color="unique_users",
    hover_name="course_id",
    title="Course Activity: Events vs Unique Users (Top 20)",
    labels={"unique_users": "Unique Users", "total_events": "Total Events"},
)
fig.update_layout(showlegend=False)
fig.write_html("figures/course_activity_viz.html")
print("✅ Course activity visualization saved to figures/course_activity_viz.html")

# %%
# User engagement analysis (top 500 users)
print("\n👥 Analyzing user engagement...")
user_stats = duckdb_con.sql(f"""
    SELECT
        context.user_id as user_id,
        COUNT(*) as total_events,
        COUNT(DISTINCT context.course_id) as courses_enrolled,
        MIN(year || '-' || month || '-' || day) as first_activity,
        MAX(year || '-' || month || '-' || day) as last_activity
    FROM {DUCKDB_EVENTS_VIEW}
    WHERE context.user_id IS NOT NULL
    GROUP BY context.user_id
    ORDER BY total_events DESC
    LIMIT 500
""").df()

print("Top 10 Most Active Users:")
print(user_stats.head(10))

# %%
# User engagement distribution
print("📊 Creating user engagement visualization...")
fig = px.histogram(
    user_stats,
    x="total_events",
    title="Distribution of User Activity Levels (Top 500)",
    labels={"total_events": "Total Events per User"},
    marginal="box",
    nbins=50,
)
fig.update_layout(showlegend=False)
fig.write_html("figures/user_engagement_viz.html")
print("✅ User engagement visualization saved to figures/user_engagement_viz.html")

# %%
# Video watching patterns (if play_video events exist)
print("\n🎥 Analyzing video watching patterns...")
video_stats = duckdb_con.sql(f"""
    SELECT
        event.id as video_id,
        COUNT(*) as total_views,
        COUNT(DISTINCT context.user_id) as unique_viewers,
        AVG(CAST(event.currentTime as FLOAT)) as avg_watch_time
    FROM {DUCKDB_EVENTS_VIEW}
    WHERE event_type = 'play_video'
      AND event.id IS NOT NULL
      AND event.currentTime IS NOT NULL
    GROUP BY event.id
    ORDER BY total_views DESC
    LIMIT 20
""").df()

if len(video_stats) > 0:
    print("Top 20 Most Watched Videos:")
    print(video_stats.head(10))

    # Video engagement visualization
    print("📊 Creating video engagement visualization...")
    fig = px.scatter(
        video_stats,
        x="unique_viewers",
        y="total_views",
        size="avg_watch_time",
        color="avg_watch_time",
        hover_name="video_id",
        title="Video Engagement: Views vs Unique Viewers (Top 20)",
        labels={
            "unique_viewers": "Unique Viewers",
            "total_views": "Total Views",
            "avg_watch_time": "Average Watch Time (seconds)",
        },
    )
    fig.update_layout(showlegend=False)
    fig.write_html("figures/video_engagement_viz.html")
    print(
        "✅ Video engagement visualization saved to figures/video_engagement_viz.html"
    )
else:
    print("No play_video events found in sample")

# %%
print("\n" + "=" * 60)
print("🎉 Data Exploration Complete!")
print("📁 Generated visualizations in figures/ directory:")
print("   • event_types_viz.html")
print("   • monthly_trends_viz.html")
print("   • course_activity_viz.html")
print("   • user_engagement_viz.html")
if len(video_stats) > 0:
    print("   • video_engagement_viz.html")
print("\n💡 Next steps for deeper analysis:")
print("   • Open HTML files in your browser to view interactive visualizations")
print("   • Adjust sample sizes for more detailed analysis")
print("   • Focus on specific time periods, courses, or user segments")
print("   • Explore correlations between different metrics")
print("   • Consider upgrading to DuckDB's Delta extension for better performance")
print("\n🎯 Predictive Modeling Path:")
print("   • Define success outcomes (completion, grades, certification)")
print("   • Extract behavioral features from event trajectories")
print("   • Build time-series features for early prediction")
print("   • Train models to predict learner success from behavior patterns")
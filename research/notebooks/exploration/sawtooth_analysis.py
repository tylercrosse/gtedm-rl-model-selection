# %%
"""
Saw-Tooth Spike Analysis
========================

This notebook investigates the saw-tooth pattern in in-person courses
to identify which event types are responsible for the periodic spikes.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import clickhouse_connect
from datetime import timedelta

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

# Configuration
CLICKHOUSE_HOST = os.getenv("CLICKHOUSE_HOST", "localhost")
CLICKHOUSE_PORT = int(os.getenv("CLICKHOUSE_PORT", "8123"))
CLICKHOUSE_USER = os.getenv("CLICKHOUSE_USER", "default")
CLICKHOUSE_PASSWORD = os.getenv("CLICKHOUSE_PASSWORD", "your_secure_password")
EVENTS_TABLE = "edx_analytics.events"

# Output Directory for Plots
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
PLOTS_DIR = os.path.join(REPO_ROOT, "report", "figures")
os.makedirs(PLOTS_DIR, exist_ok=True)

# Color palette
husl_colors = sns.color_palette("husl", 8)
MODE_PALETTE = {"Online": husl_colors[0], "In-Person": husl_colors[1]}


# %%
def create_clickhouse_client():
    """Create a ClickHouse client connection."""
    try:
        client = clickhouse_connect.get_client(
            host=CLICKHOUSE_HOST,
            port=CLICKHOUSE_PORT,
            username=CLICKHOUSE_USER,
            password=CLICKHOUSE_PASSWORD,
        )
        print("✅ Connected to ClickHouse.")
        return client
    except Exception as exc:
        print(f"❌ Unable to connect to ClickHouse: {exc}")
        raise


client = create_clickhouse_client()


# %%
def determine_mode(course_id):
    """Determine if course is Online or In-Person based on course_id."""
    try:
        parts = course_id.split("+")
        if len(parts) >= 2:
            course_number = parts[1]
            if "x" in course_number.lower():
                return "Online"
    except:
        pass
    return "In-Person"


# %%
print("📊 Fetching course list and identifying in-person courses...")

courses_df = client.query_df(f"""
SELECT
    course_id,
    MIN(toDate(event_time)) as start_date,
    MAX(toDate(event_time)) as end_date,
    COUNT(DISTINCT user_id) as student_count,
    COUNT(*) as total_events
FROM {EVENTS_TABLE}
WHERE course_id != ''
GROUP BY course_id
ORDER BY start_date
""")

courses_df["mode"] = courses_df["course_id"].apply(determine_mode)
in_person_courses = courses_df[courses_df["mode"] == "In-Person"]["course_id"].tolist()

print(f"Found {len(in_person_courses)} in-person courses:")
for course in in_person_courses:
    print(f"  - {course}")

# %%
print("\n🔍 Fetching detailed event data by type and day of week...")

# Query to get daily event counts broken down by event_type and day of week
event_breakdown_df = client.query_df(f"""
SELECT
    course_id,
    toDate(event_time) as date,
    toDayOfWeek(event_time) as day_of_week,  -- 1=Monday, 7=Sunday
    event_type,
    COUNT(*) as event_count
FROM {EVENTS_TABLE}
WHERE course_id IN ({",".join([f"'{c}'" for c in in_person_courses])})
GROUP BY course_id, date, day_of_week, event_type
ORDER BY course_id, date, event_type
""")

event_breakdown_df["date"] = pd.to_datetime(event_breakdown_df["date"])
event_breakdown_df["mode"] = event_breakdown_df["course_id"].apply(determine_mode)

# Map day of week to names
day_names = {
    1: "Monday",
    2: "Tuesday",
    3: "Wednesday",
    4: "Thursday",
    5: "Friday",
    6: "Saturday",
    7: "Sunday",
}
event_breakdown_df["day_name"] = event_breakdown_df["day_of_week"].map(day_names)

print(f"Loaded {len(event_breakdown_df)} daily event type records.")

# %%
print("\n📊 Event Type Distribution by Day of Week")

# Aggregate across all in-person courses
dow_event_summary = (
    event_breakdown_df.groupby(["day_of_week", "day_name", "event_type"])["event_count"]
    .sum()
    .reset_index()
)
dow_event_summary = dow_event_summary.sort_values("day_of_week")

# Get top event types overall
top_event_types = (
    event_breakdown_df.groupby("event_type")["event_count"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
    .index.tolist()
)

# Filter to top event types for clearer visualization
dow_top_events = dow_event_summary[
    dow_event_summary["event_type"].isin(top_event_types)
]

plt.figure(figsize=FIGSIZE_2COL)
for event_type in top_event_types:
    data = dow_top_events[dow_top_events["event_type"] == event_type]
    plt.plot(
        data["day_of_week"],
        data["event_count"],
        marker="o",
        label=event_type,
        linewidth=2,
    )

plt.xlabel("Day of Week")
plt.ylabel("Total Event Count")
plt.title("Event Type Distribution by Day of Week (In-Person Courses)")
plt.xticks(range(1, 8), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(
    os.path.join(PLOTS_DIR, "event_types_by_day_of_week.pdf"), bbox_inches="tight"
)
plt.savefig(
    os.path.join(PLOTS_DIR, "event_types_by_day_of_week.png"),
    dpi=300,
    bbox_inches="tight",
)
plt.show()

# %%
print("\n📈 Total Events by Day of Week")

total_by_dow = (
    event_breakdown_df.groupby(["day_of_week", "day_name"])["event_count"]
    .sum()
    .reset_index()
)
total_by_dow = total_by_dow.sort_values("day_of_week")

plt.figure(figsize=FIGSIZE_2COL)
plt.bar(
    total_by_dow["day_of_week"],
    total_by_dow["event_count"],
    color=MODE_PALETTE["In-Person"],
    alpha=0.7,
    edgecolor="black",
)
plt.xlabel("Day of Week")
plt.ylabel("Total Event Count")
plt.title("Total Events by Day of Week (In-Person Courses)")
plt.xticks(range(1, 8), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
plt.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "total_events_by_day_of_week_2col.pdf"))
plt.savefig(os.path.join(PLOTS_DIR, "total_events_by_day_of_week_2col.png"), dpi=300)
plt.show()

print("\nTotal events by day:")
print(total_by_dow)

# %%
print("\n🔥 Weekday vs Weekend Comparison")

event_breakdown_df["is_weekend"] = event_breakdown_df["day_of_week"].isin([6, 7])

weekday_weekend = (
    event_breakdown_df.groupby(["is_weekend", "event_type"])["event_count"]
    .sum()
    .reset_index()
)
weekday_weekend["period"] = weekday_weekend["is_weekend"].map(
    {False: "Weekday", True: "Weekend"}
)

# Focus on top event types
top_events_ww = weekday_weekend[weekday_weekend["event_type"].isin(top_event_types)]

plt.figure(figsize=FIGSIZE_2COL)
sns.barplot(data=top_events_ww, x="event_type", y="event_count", hue="period")
plt.xticks(rotation=45, ha="right")
plt.xlabel("Event Type")
plt.ylabel("Total Event Count")
plt.title("Weekday vs Weekend Event Distribution (In-Person Courses)")
plt.legend(title="Period")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "weekday_vs_weekend_events_2col.pdf"))
plt.savefig(os.path.join(PLOTS_DIR, "weekday_vs_weekend_events_2col.png"), dpi=300)
plt.show()

# %%
print("\n📉 Event Type Contribution to Saw-Tooth Pattern")

# Calculate the ratio of weekday to weekend events for each type
event_type_ratios = []
for event_type in top_event_types:
    weekday_count = weekday_weekend[
        (weekday_weekend["event_type"] == event_type)
        & (weekday_weekend["period"] == "Weekday")
    ]["event_count"].sum()

    weekend_count = weekday_weekend[
        (weekday_weekend["event_type"] == event_type)
        & (weekday_weekend["period"] == "Weekend")
    ]["event_count"].sum()

    if weekend_count > 0:
        ratio = weekday_count / weekend_count
    else:
        ratio = float("inf") if weekday_count > 0 else 1.0

    event_type_ratios.append(
        {
            "event_type": event_type,
            "weekday_count": weekday_count,
            "weekend_count": weekend_count,
            "weekday_to_weekend_ratio": ratio,
            "total_count": weekday_count + weekend_count,
        }
    )

ratio_df = pd.DataFrame(event_type_ratios).sort_values(
    "weekday_to_weekend_ratio", ascending=False
)

print("\nEvent types ranked by weekday/weekend ratio (higher = more weekday-heavy):")
print(ratio_df.to_string(index=False))

plt.figure(figsize=FIGSIZE_2COL)
plt.barh(
    ratio_df["event_type"],
    ratio_df["weekday_to_weekend_ratio"],
    color=MODE_PALETTE["In-Person"],
    alpha=0.7,
    edgecolor="black",
)
plt.xlabel("Weekday/Weekend Ratio")
plt.ylabel("Event Type")
plt.title(
    "Event Types Contributing to Saw-Tooth Pattern\n(Higher ratio = More responsible for weekday spikes)"
)
plt.axvline(
    x=1.0, color="red", linestyle="--", linewidth=2, label="Equal weekday/weekend"
)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "event_type_sawtooth_contribution_2col.pdf"))
plt.savefig(os.path.join(PLOTS_DIR, "event_type_sawtooth_contribution_2col.png"), dpi=300)
plt.show()

# %%
print("\n📅 Per-Course Saw-Tooth Analysis")

# For each in-person course, show the pattern
for course_id in in_person_courses[:3]:  # Show first 3 courses as examples
    course_data = event_breakdown_df[event_breakdown_df["course_id"] == course_id]

    # Aggregate by date and event type
    daily_by_type = (
        course_data.groupby(["date", "event_type"])["event_count"].sum().reset_index()
    )

    # Get top 5 event types for this course
    top_5_types = (
        course_data.groupby("event_type")["event_count"]
        .sum()
        .sort_values(ascending=False)
        .head(5)
        .index.tolist()
    )

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=FIGSIZE_2COL)

    # Plot 1: Stacked area chart of event types over time
    pivot_data = (
        daily_by_type[daily_by_type["event_type"].isin(top_5_types)]
        .pivot(index="date", columns="event_type", values="event_count")
        .fillna(0)
    )

    pivot_data.plot.area(ax=ax1, alpha=0.7)
    ax1.set_title(f"{course_id}\nDaily Events by Type (Top 5)")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Event Count")
    ax1.legend(title="Event Type", bbox_to_anchor=(1.05, 1), loc="upper left")
    ax1.grid(True, alpha=0.3)

    # Plot 2: Total events with day of week markers
    daily_total = (
        course_data.groupby(["date", "day_of_week", "day_name"])["event_count"]
        .sum()
        .reset_index()
    )

    # Color by weekday vs weekend
    colors = ["red" if dow in [6, 7] else "blue" for dow in daily_total["day_of_week"]]

    ax2.scatter(
        daily_total["date"], daily_total["event_count"], c=colors, alpha=0.6, s=50
    )
    ax2.plot(daily_total["date"], daily_total["event_count"], alpha=0.3, color="gray")
    ax2.set_title("Total Daily Events (Blue=Weekday, Red=Weekend)")
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Total Event Count")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(
        os.path.join(
            PLOTS_DIR,
            f"sawtooth_analysis_{course_id.replace('/', '_').replace('+', '_')}.pdf",
        ),
        bbox_inches="tight",
    )
    plt.savefig(
        os.path.join(
            PLOTS_DIR,
            f"sawtooth_analysis_{course_id.replace('/', '_').replace('+', '_')}.png",
        ),
        dpi=300,
        bbox_inches="tight",
    )
    plt.show()

# %%
print("\n✅ Saw-Tooth Analysis Complete.")
print("\nKey Findings:")
print(
    "1. Check 'event_types_by_day_of_week.png' to see which event types spike on specific days"
)
print("2. Check 'total_events_by_day_of_week.png' to see the overall weekly pattern")
print("3. Check 'weekday_vs_weekend_events.png' to compare weekday vs weekend activity")
print(
    "4. Check 'event_type_sawtooth_contribution.png' to identify the main contributors"
)
print("5. Check individual course analysis plots for detailed patterns")
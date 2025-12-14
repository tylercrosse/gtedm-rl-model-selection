# %%
"""
Course Data Analysis Notebook
=============================

This notebook explores the course data to understand:
1. Course instances and their dates
2. Student enrollment counts and demographics (Online vs In-Person)
3. Grade distributions and dropout rates
4. Interaction summary statistics
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import clickhouse_connect
from datetime import timedelta

# Add project root to path for imports
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO_ROOT)

# Import figure utilities
from utils.figure_utils import set_size, RCPARAMS

# Set up plotting style
plt.style.use("ggplot")
sns.set_palette("husl")
plt.rcParams.update(RCPARAMS["full"])  # Full-width figures

# Configuration
CLICKHOUSE_HOST = os.getenv("CLICKHOUSE_HOST", "localhost")
CLICKHOUSE_PORT = int(os.getenv("CLICKHOUSE_PORT", "8123"))
CLICKHOUSE_USER = os.getenv("CLICKHOUSE_USER", "default")
CLICKHOUSE_PASSWORD = os.getenv("CLICKHOUSE_PASSWORD", "your_secure_password")
EVENTS_TABLE = "edx_analytics.events"

# Output Directory for Plots
PLOTS_DIR = os.path.join(REPO_ROOT, "report", "figures")
os.makedirs(PLOTS_DIR, exist_ok=True)
print(f"Saving plots to: {PLOTS_DIR}")

# Color palette for consistent mode visualization
# Using colors from the 'husl' palette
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
print("📊 Fetching Course Instance Data...")

# Query to get course instances, dates, and student counts
courses_df = client.query_df(f"""
SELECT
    course_id,
    MIN(toDate(event_time)) as start_date,
    MAX(toDate(event_time)) as end_date,
    dateDiff('day', MIN(toDate(event_time)), MAX(toDate(event_time))) as duration_days,
    COUNT(DISTINCT user_id) as student_count,
    COUNT(*) as total_events
FROM {EVENTS_TABLE}
WHERE course_id != ''
GROUP BY course_id
ORDER BY start_date
""")
courses_df["start_date"] = pd.to_datetime(courses_df["start_date"])
courses_df["end_date"] = pd.to_datetime(courses_df["end_date"])

# %%
print("\n📅 Sorting Course IDs by Date Suffix")


def extract_course_sort_key(course_id):
    """
    Extracts a sort key from the course_id.
    Primary Sort: Year and Term from suffix (e.g., '3T2018').
    Secondary Sort: Roman numeral from course number (e.g., 'CS1301xIII').
    Returns a tuple (year, term, roman_val).
    """
    import re

    year, term = 0, 0
    roman_val = 0

    try:
        parts = course_id.split("+")

        # Primary: Date Suffix
        suffix = parts[-1]
        match = re.search(r"(\d)T(\d{4})", suffix)
        if match:
            term = int(match.group(1))
            year = int(match.group(2))

        # Secondary: Roman Numeral in Course Number (middle part)
        if len(parts) >= 2:
            course_number = parts[1]
            # Check for roman numerals at the end of the course number
            # We'll just look for standard I, II, III, IV suffixes
            roman_map = {"I": 1, "II": 2, "III": 3, "IV": 4}
            for roman, val in roman_map.items():
                if course_number.endswith(roman):
                    # Check if it's a valid suffix (e.g. not just 'I' inside a word,
                    # though for course codes it's usually distinct)
                    # To be safe, we can check if it's preceded by 'x' or just take the longest match
                    # Let's take the longest match (IV > V > I) - wait, simple map iteration order matters
                    # Let's reverse sort keys by length to match longest first
                    pass

            # Better approach: Regex for specific known suffixes
            # Assuming format like ...xI, ...xII, ...xIII
            roman_match = re.search(r"x(IV|III|II|I)$", course_number)
            if roman_match:
                r_str = roman_match.group(1)
                roman_val = roman_map.get(r_str, 0)

    except Exception:
        pass

    return (year, term, roman_val)


# Create a temporary column for sorting
courses_df["sort_key"] = courses_df["course_id"].apply(extract_course_sort_key)
courses_df = courses_df.sort_values("sort_key")

print("Sorted Course IDs:")
for cid in courses_df["course_id"]:
    print(f"  {cid}")

# Clean up
courses_df = courses_df.drop(columns=["sort_key"])

# Capture the sorted order for consistent plotting
sorted_course_ids = courses_df["course_id"].tolist()


# Heuristic for Online vs In-Person
# We assume standard format: course-v1:Org+CourseNumber+Run
# If 'x' is in the CourseNumber (e.g. CS1301x), it's likely Online/MOOC.
# If not (e.g. CS1301), it's likely In-Person/SPOC.
def determine_mode(course_id):
    try:
        parts = course_id.split("+")
        if len(parts) >= 2:
            course_number = parts[1]
            if "x" in course_number.lower():
                return "Online"
    except:
        pass
    return "In-Person"


courses_df["mode"] = courses_df["course_id"].apply(determine_mode)

print(f"Found {len(courses_df)} course instances.")
print(courses_df[["course_id", "start_date", "end_date", "student_count", "mode"]])

# %%
print("\n📈 Course Instances Over Time")

plt.figure(figsize=set_size("full", aspect="tall"))
for _, row in courses_df.iterrows():
    color = MODE_PALETTE[row["mode"]]
    plt.plot(
        [row["start_date"], row["end_date"]],
        [row["course_id"], row["course_id"]],
        marker="|",
        linewidth=4,
        color=color,
        label=row["mode"],
    )

# Deduplicate legend
handles, labels = plt.gca().get_legend_handles_labels()
by_label = dict(zip(labels, handles))
plt.legend(by_label.values(), by_label.keys())

plt.title("Course Instance Timelines")
plt.xlabel("Date")
plt.ylabel("Course ID")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "course_instance_timelines_full.pdf"), bbox_inches="tight")
plt.savefig(os.path.join(PLOTS_DIR, "course_instance_timelines_full.png"), dpi=300, bbox_inches="tight")
plt.show()

# %%
print("\n👥 Enrollment Breakdown")

enrollment_by_mode = courses_df.groupby("mode")["student_count"].sum().reset_index()
print(enrollment_by_mode)

plt.figure(figsize=set_size("full"))
sns.barplot(
    data=courses_df,
    x="course_id",
    y="student_count",
    hue="mode",
    order=sorted_course_ids,
    palette=MODE_PALETTE,
)
plt.xticks(rotation=45, ha="right")
plt.title("Student Enrollment per Course Instance")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "student_enrollment_per_course_full.pdf"), bbox_inches="tight")
plt.savefig(os.path.join(PLOTS_DIR, "student_enrollment_per_course_full.png"), dpi=300, bbox_inches="tight")
plt.show()

# %%
print("\n🎓 Grade Distribution & Dropout Analysis")

# We need to fetch grades and activity duration for students
# This can be heavy, so we'll aggregate in ClickHouse

print("Fetching student performance data (this may take a moment)...")
student_perf_df = client.query_df(f"""
SELECT
    course_id,
    user_id,
    -- Grade (from problem_check events)
    AVG(toFloat64OrNull(JSONExtractString(event_json, 'grade'))) as avg_grade,
    MAX(toFloat64OrNull(JSONExtractString(event_json, 'grade'))) as max_grade,
    
    -- Activity Duration for Dropout
    dateDiff('day', MIN(toDate(event_time)), MAX(toDate(event_time))) as active_span_days,
    COUNT(*) as total_events
FROM {EVENTS_TABLE}
WHERE course_id != '' AND user_id != ''
GROUP BY course_id, user_id
HAVING total_events >= 5 -- Filter out minimal noise
""")

# Merge mode info
student_perf_df = student_perf_df.merge(
    courses_df[["course_id", "mode"]], on="course_id"
)

# Define Dropout: Active for less than 14 days (arbitrary threshold, adjustable)
DROPOUT_THRESHOLD_DAYS = 14
student_perf_df["is_dropout"] = (
    student_perf_df["active_span_days"] < DROPOUT_THRESHOLD_DAYS
)


# Grade categorization (assuming 0-1 scale)
def categorize_grade(g):
    if pd.isna(g):
        return "No Grade"
    if g >= 0.9:
        return "A"
    if g >= 0.8:
        return "B"
    if g >= 0.7:
        return "C"
    if g >= 0.6:
        return "D"
    return "F"


student_perf_df["grade_letter"] = student_perf_df["max_grade"].apply(categorize_grade)

print(f"Analyzed {len(student_perf_df)} student records.")

# %%
print("\n📊 Dropout Rates by Mode")

dropout_stats = student_perf_df.groupby("mode")["is_dropout"].mean().reset_index()
dropout_stats["retention_rate"] = 1 - dropout_stats["is_dropout"]
print(dropout_stats)

plt.figure(figsize=set_size("column"))
plt.rcParams.update(RCPARAMS["column"])  # Column-width figures
sns.barplot(data=dropout_stats, x="mode", y="is_dropout", palette=MODE_PALETTE)
plt.title(f"Dropout Rate by Mode (< {DROPOUT_THRESHOLD_DAYS} days activity)")
plt.ylabel("Dropout Rate")
plt.savefig(os.path.join(PLOTS_DIR, "dropout_rate_by_mode_col.pdf"), bbox_inches="tight")
plt.savefig(os.path.join(PLOTS_DIR, "dropout_rate_by_mode_col.png"), dpi=300, bbox_inches="tight")
plt.show()

# %%
print("\n📝 Grade Distribution by Mode")

# Filter out 'No Grade' for visualization if desired, or keep to show missingness
grades_only = student_perf_df[student_perf_df["grade_letter"] != "No Grade"]
grade_order = ["A", "B", "C", "D", "F"]

plt.figure(figsize=set_size("full"))
plt.rcParams.update(RCPARAMS["full"])  # Full-width figures
sns.countplot(
    data=grades_only,
    x="grade_letter",
    hue="mode",
    order=grade_order,
    palette=MODE_PALETTE,
)
plt.title("Grade Distribution by Course Mode")
plt.xlabel("Grade")
plt.ylabel("Count")
plt.savefig(os.path.join(PLOTS_DIR, "grade_distribution_by_mode_full.pdf"), bbox_inches="tight")
plt.savefig(os.path.join(PLOTS_DIR, "grade_distribution_by_mode_full.png"), dpi=300, bbox_inches="tight")
plt.show()

# %%
print("\n⚡ Interaction Summary Statistics")

interaction_stats = student_perf_df.groupby("mode")[
    ["total_events", "active_span_days"]
].describe()
print(interaction_stats)

# Boxplots for interactions
fig, axes = plt.subplots(1, 2, figsize=set_size("full"))

sns.boxplot(
    data=student_perf_df, x="mode", y="total_events", ax=axes[0], showfliers=False
)
axes[0].set_title("Total Events per Student (Outliers Hidden)")

sns.boxplot(data=student_perf_df, x="mode", y="active_span_days", ax=axes[1])
axes[1].set_title("Active Span (Days) per Student")

plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "interaction_summary_boxplots_full.pdf"), bbox_inches="tight")
plt.savefig(os.path.join(PLOTS_DIR, "interaction_summary_boxplots_full.png"), dpi=300, bbox_inches="tight")
plt.show()


# %%
print("\n📅 Temporal Event Distribution Analysis")

# Query daily event counts per course
print("Fetching daily event counts...")
daily_events_df = client.query_df(f"""
SELECT
    course_id,
    toDate(event_time) as date,
    COUNT(*) as event_count
FROM {EVENTS_TABLE}
WHERE course_id != ''
GROUP BY course_id, date
ORDER BY course_id, date
""")
daily_events_df["date"] = pd.to_datetime(daily_events_df["date"])

# Merge mode info
daily_events_df = daily_events_df.merge(
    courses_df[["course_id", "mode"]], on="course_id"
)

print(f"Loaded {len(daily_events_df)} daily records.")

# %%
print("\n🔥 Activity Heatmap (Course vs Date)")

# Create labels with mode for better distinction
daily_events_df["course_label"] = (
    daily_events_df["course_id"] + " (" + daily_events_df["mode"] + ")"
)

# Create sorted labels based on the sorted_course_ids
# We can use a dictionary map for efficiency
id_to_label = dict(zip(daily_events_df["course_id"], daily_events_df["course_label"]))
sorted_course_labels = [
    id_to_label[cid] for cid in sorted_course_ids if cid in id_to_label
]

# Pivot for heatmap: Rows=Course Label, Cols=Date, Values=Log(Events)
# We use log scale because event counts can vary wildly
heatmap_data = daily_events_df.pivot(
    index="course_label", columns="date", values="event_count"
).fillna(0)
# Reindex to ensure sorted order
heatmap_data = heatmap_data.reindex(sorted_course_labels)
heatmap_data_log = np.log1p(heatmap_data)

plt.figure(figsize=set_size("full", aspect="square"))
sns.heatmap(heatmap_data_log, cmap="viridis", cbar_kws={"label": "Log(Event Count)"})
plt.title("Daily Activity Intensity per Course")
plt.xlabel("Date")
plt.ylabel("Course")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "activity_heatmap_full.pdf"), bbox_inches="tight")
plt.savefig(os.path.join(PLOTS_DIR, "activity_heatmap_full.png"), dpi=300, bbox_inches="tight")
plt.show()

# %%
print("\n📈 Relative Time Engagement Curves")

# Calculate "Day Number" relative to course start
# We need the start date for each course again
# Ensure we don't have duplicate columns if re-running
if "start_date" in daily_events_df.columns:
    daily_events_df = daily_events_df.drop(columns=["start_date"])

daily_events_df = daily_events_df.merge(
    courses_df[["course_id", "start_date"]], on="course_id"
)

# --- Active Start Alignment ---
# Find the first date where events >= 100 (or some threshold)
ACTIVE_START_THRESHOLD = 100
active_starts = (
    daily_events_df[daily_events_df["event_count"] >= ACTIVE_START_THRESHOLD]
    .groupby("course_id")["date"]
    .min()
    .reset_index()
    .rename(columns={"date": "active_start_date"})
)

# Merge active start date back
if "active_start_date" in daily_events_df.columns:
    daily_events_df = daily_events_df.drop(columns=["active_start_date"])

daily_events_df = daily_events_df.merge(active_starts, on="course_id", how="left")

# If no active start found (never reached threshold), fall back to original start_date
daily_events_df["active_start_date"] = daily_events_df["active_start_date"].fillna(
    daily_events_df["start_date"]
)

# Recalculate day_number relative to ACTIVE start
daily_events_df["day_number"] = (
    daily_events_df["date"] - daily_events_df["active_start_date"]
).dt.days

# Filter out days before the active start
daily_events_df = daily_events_df[daily_events_df["day_number"] >= 0]

# Filter to reasonable window (e.g., 0 to 120 days) to avoid outliers stretching the plot
valid_days = daily_events_df[
    (daily_events_df["day_number"] >= 0) & (daily_events_df["day_number"] <= 120)
]

plt.figure(figsize=set_size("full"))
sns.lineplot(
    data=valid_days,
    x="day_number",
    y="event_count",
    hue="mode",
    estimator="mean",
    palette=MODE_PALETTE,
)
plt.title("Average Daily Engagement (Relative to Course Start)")
plt.xlabel("Days Since Course Start")
plt.ylabel("Average Events per Course")
plt.grid(True)
plt.savefig(os.path.join(PLOTS_DIR, "relative_time_engagement_full.pdf"), bbox_inches="tight")
plt.savefig(os.path.join(PLOTS_DIR, "relative_time_engagement_full.png"), dpi=300, bbox_inches="tight")
plt.show()


# %%
def plot_course_timelines(df, days_window, min_max_events):
    print(f"\n📊 Per-Course Event Timelines (First {days_window} Days)")

    # Filter to window FIRST
    window_df = df[(df["day_number"] >= 0) & (df["day_number"] <= days_window)].copy()

    # Calculate max daily events per course WITHIN this window
    course_max_events = window_df.groupby("course_id")["event_count"].max()
    active_courses = course_max_events[course_max_events >= min_max_events].index

    print(
        f"Filtering courses: Keeping {len(active_courses)} out of {len(course_max_events)} courses (Max Daily Events >= {min_max_events} in first {days_window} days)"
    )

    # Filter the window dataframe to only active courses
    window_df = window_df[window_df["course_id"].isin(active_courses)]

    if window_df.empty:
        print(
            f"⚠️ No courses found with >= {min_max_events} events in the first {days_window} days."
        )
        return

    # Create a FacetGrid
    # Filter sorted_course_ids to only those in the active set to maintain order
    plot_order = [cid for cid in sorted_course_ids if cid in active_courses]

    g = sns.FacetGrid(
        window_df,
        col="course_id",
        col_wrap=4,
        height=3,
        aspect=1.5,
        sharey=False,
        col_order=plot_order,
        hue="mode",
        palette=MODE_PALETTE,
    )
    g.map(sns.lineplot, "day_number", "event_count")
    g.add_legend()

    g.set_titles("{col_name}")
    g.set_axis_labels("Days Since Start", "Daily Events")
    plt.subplots_adjust(top=0.9)
    g.fig.suptitle(
        f"Daily Event Counts per Course (First {days_window} Days, Max Daily Events >= {min_max_events})"
    )
    g.savefig(
        os.path.join(PLOTS_DIR, f"daily_event_counts_per_course_{days_window}d.png")
    )
    g.savefig(
        os.path.join(PLOTS_DIR, f"daily_event_counts_per_course_{days_window}d.pdf")
    )
    plt.show()


# Plot for 365 days
plot_course_timelines(daily_events_df, 365, 5000)

# Plot for 730 days
# plot_course_timelines(daily_events_df, 730, 5000)

# %%
print("\n✅ Analysis Complete.")
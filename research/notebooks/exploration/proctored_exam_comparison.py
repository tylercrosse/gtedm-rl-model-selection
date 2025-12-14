# %%
"""
Proctored Exam Comparison
=========================

Compare proctored exam events between online and in-person courses.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import clickhouse_connect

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
print("🔍 Checking for proctored exam events across all courses...\n")

# Get all courses with their modes
courses_df = client.query_df(f"""
SELECT DISTINCT course_id
FROM {EVENTS_TABLE}
WHERE course_id != ''
""")
courses_df["mode"] = courses_df["course_id"].apply(determine_mode)

online_courses = courses_df[courses_df["mode"] == "Online"]["course_id"].tolist()
in_person_courses = courses_df[courses_df["mode"] == "In-Person"]["course_id"].tolist()

print(f"Total courses: {len(courses_df)}")
print(f"  - Online: {len(online_courses)}")
print(f"  - In-Person: {len(in_person_courses)}")

# %%
print("\n📊 Querying proctored exam events...\n")

# Query for all events containing 'exam' in the event_type
exam_events_df = client.query_df(f"""
SELECT
    course_id,
    event_type,
    COUNT(*) as event_count
FROM {EVENTS_TABLE}
WHERE event_type LIKE '%exam%'
GROUP BY course_id, event_type
ORDER BY event_count DESC
""")

exam_events_df["mode"] = exam_events_df["course_id"].apply(determine_mode)

print(
    f"Found {len(exam_events_df)} course-event_type combinations with 'exam' in the name"
)

# %%
print("\n📋 Proctored Exam Events by Mode:\n")

# Aggregate by mode and event type
exam_by_mode = (
    exam_events_df.groupby(["mode", "event_type"])["event_count"].sum().reset_index()
)
exam_by_mode = exam_by_mode.sort_values(
    ["mode", "event_count"], ascending=[True, False]
)

print("=" * 100)
for mode in ["Online", "In-Person"]:
    mode_data = exam_by_mode[exam_by_mode["mode"] == mode]
    print(f"\n{mode} Courses:")
    print("-" * 100)
    if len(mode_data) > 0:
        for _, row in mode_data.iterrows():
            print(f"  {row['event_type']:<60} {row['event_count']:>10,}")
    else:
        print("  No exam-related events found")
print("\n" + "=" * 100)

# %%
print("\n📊 Summary Statistics:\n")

online_exam_count = exam_events_df[exam_events_df["mode"] == "Online"][
    "event_count"
].sum()
in_person_exam_count = exam_events_df[exam_events_df["mode"] == "In-Person"][
    "event_count"
].sum()

online_courses_with_exams = exam_events_df[exam_events_df["mode"] == "Online"][
    "course_id"
].nunique()
in_person_courses_with_exams = exam_events_df[exam_events_df["mode"] == "In-Person"][
    "course_id"
].nunique()

print(f"Total exam-related events:")
print(
    f"  - Online: {online_exam_count:,} events across {online_courses_with_exams} courses"
)
print(
    f"  - In-Person: {in_person_exam_count:,} events across {in_person_courses_with_exams} courses"
)

print(f"\nCourses with exam events:")
print(
    f"  - Online: {online_courses_with_exams}/{len(online_courses)} ({100 * online_courses_with_exams / len(online_courses):.1f}%)"
)
print(
    f"  - In-Person: {in_person_courses_with_exams}/{len(in_person_courses)} ({100 * in_person_courses_with_exams / len(in_person_courses):.1f}%)"
)

# %%
print("\n🔬 Specifically checking for 'proctored' exam events:\n")

proctored_events = exam_events_df[
    exam_events_df["event_type"].str.contains("proctored", case=False, na=False)
]

if len(proctored_events) > 0:
    proctored_by_mode = proctored_events.groupby("mode")["event_count"].sum()
    print("Proctored exam events by mode:")
    for mode in ["Online", "In-Person"]:
        if mode in proctored_by_mode.index:
            print(f"  - {mode}: {proctored_by_mode[mode]:,} events")
        else:
            print(f"  - {mode}: 0 events")

    print("\nCourses with proctored exams:")
    for mode in ["Online", "In-Person"]:
        mode_courses = proctored_events[proctored_events["mode"] == mode][
            "course_id"
        ].unique()
        print(f"\n{mode} ({len(mode_courses)} courses):")
        for course in sorted(mode_courses):
            course_count = proctored_events[
                (proctored_events["course_id"] == course)
                & (proctored_events["mode"] == mode)
            ]["event_count"].sum()
            print(f"  - {course}: {course_count:,} events")
else:
    print("No proctored exam events found in the data.")

# %%
print("\n📊 Visualization: Exam Events by Mode\n")

if len(exam_by_mode) > 0:
    # Get top event types
    top_exam_types = (
        exam_by_mode.groupby("event_type")["event_count"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .index
    )

    plot_data = exam_by_mode[exam_by_mode["event_type"].isin(top_exam_types)]

    plt.figure(figsize=FIGSIZE_2COL)

    # Pivot for grouped bar chart
    pivot_data = plot_data.pivot(
        index="event_type", columns="mode", values="event_count"
    ).fillna(0)

    pivot_data.plot(
        kind="barh",
        color=[MODE_PALETTE["Online"], MODE_PALETTE["In-Person"]],
        alpha=0.7,
        edgecolor="black",
    )
    plt.xlabel("Event Count")
    plt.ylabel("Event Type")
    plt.title("Top 10 Exam-Related Events by Course Mode")
    plt.legend(title="Course Mode")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "exam_events_by_mode_2col.pdf"))
    plt.savefig(os.path.join(PLOTS_DIR, "exam_events_by_mode_2col.png"), dpi=300)
    plt.show()

# %%
print("\n✅ Analysis Complete.")
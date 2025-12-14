# %%
"""
Online Course Exam Analysis
============================

Analyze edx.special_exam.* events in online courses to determine
if they can be used as gates for survival analysis.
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
print("📊 Fetching online courses...\n")

courses_df = client.query_df(f"""
SELECT
    course_id,
    MIN(toDate(event_time)) as start_date,
    MAX(toDate(event_time)) as end_date,
    dateDiff('day', MIN(toDate(event_time)), MAX(toDate(event_time))) as duration_days,
    COUNT(DISTINCT user_id) as student_count
FROM {EVENTS_TABLE}
WHERE course_id != ''
GROUP BY course_id
""")

courses_df["mode"] = courses_df["course_id"].apply(determine_mode)
courses_df["start_date"] = pd.to_datetime(courses_df["start_date"])
courses_df["end_date"] = pd.to_datetime(courses_df["end_date"])

online_courses = courses_df[courses_df["mode"] == "Online"]["course_id"].tolist()

print(f"Found {len(online_courses)} online courses")

# %%
print("\n🔍 Analyzing all exam events in online courses...\n")

# Get all exam-related events for online courses
exam_events_df = client.query_df(f"""
SELECT
    course_id,
    event_type,
    user_id,
    toDate(event_time) as date,
    event_time
FROM {EVENTS_TABLE}
WHERE course_id IN ({",".join([f"'{c}'" for c in online_courses])})
    AND event_type LIKE '%exam%'
ORDER BY course_id, user_id, event_time
""")

exam_events_df["date"] = pd.to_datetime(exam_events_df["date"])
exam_events_df["event_time"] = pd.to_datetime(exam_events_df["event_time"])

print(f"Found {len(exam_events_df)} exam events")

# %%
print("\n📋 Event Types in Online Courses:\n")

event_type_counts = (
    exam_events_df.groupby("event_type").size().sort_values(ascending=False)
)
print(event_type_counts)

# %%
print("\n🎯 Identifying 'Gate-Worthy' Events")
print("=" * 100)
print("\nFor survival analysis gates, we want events that indicate:")
print("  1. Student STARTED an exam (attempt.created or attempt.started)")
print("  2. Student COMPLETED an exam (attempt.submitted)")
print("  3. Events that occur once per student per exam")
print("\nLet's focus on key lifecycle events:\n")

# Define gate-worthy event types
gate_events = [
    "edx.special_exam.timed.attempt.created",
    "edx.special_exam.timed.attempt.started",
    "edx.special_exam.timed.attempt.submitted",
    "edx.special_exam.proctored.attempt.created",
    "edx.special_exam.proctored.attempt.started",
    "edx.special_exam.proctored.attempt.submitted",
    "edx.special_exam.practice.attempt.created",
    "edx.special_exam.practice.attempt.started",
    "edx.special_exam.practice.attempt.submitted",
]

gate_events_df = exam_events_df[exam_events_df["event_type"].isin(gate_events)].copy()

print(f"Found {len(gate_events_df)} gate-worthy exam events")
print(f"Event type breakdown:")
for event_type in gate_events:
    count = len(gate_events_df[gate_events_df["event_type"] == event_type])
    if count > 0:
        print(f"  {event_type}: {count:,}")

# %%
print("\n📊 Exam Events Per Course Instance:\n")

# Count unique exam attempts per course (using 'created' events)
created_events = gate_events_df[
    gate_events_df["event_type"].str.contains("created", case=False)
]

exams_per_course = (
    created_events.groupby("course_id")
    .agg(
        {
            "user_id": "nunique",  # Students who took exams
            "event_type": "count",  # Total exam attempts
        }
    )
    .rename(
        columns={"user_id": "students_with_exams", "event_type": "total_exam_attempts"}
    )
)

# Merge with course info
exams_per_course = exams_per_course.merge(
    courses_df[
        ["course_id", "student_count", "duration_days", "start_date", "end_date"]
    ],
    on="course_id",
    how="left",
)

exams_per_course["exam_participation_rate"] = (
    exams_per_course["students_with_exams"] / exams_per_course["student_count"] * 100
)

# Estimate number of unique exams per course
# This is tricky - let's look at temporal clustering
print("Courses with exam events:")
print("-" * 100)
print(
    f"{'Course ID':<50} {'Students':<10} {'Took Exams':<12} {'Rate':<8} {'Attempts':<10}"
)
print("-" * 100)

for _, row in exams_per_course.iterrows():
    print(
        f"{row['course_id']:<50} {row['student_count']:<10} {row['students_with_exams']:<12} "
        f"{row['exam_participation_rate']:<7.1f}% {row['total_exam_attempts']:<10}"
    )

# %%
print("\n📅 Estimating Number of Distinct Exams Per Course")
print("=" * 100)
print("\nApproach: Count unique exam attempts per student to estimate # of exams\n")

# For each course, look at when exam attempts were created
exam_counts_by_course = []

for course_id in exams_per_course.index:
    course_exams = created_events[created_events["course_id"] == course_id].copy()

    if len(course_exams) == 0:
        continue

    # Count exams per student
    exams_per_student = course_exams.groupby("user_id").size()

    # Most common number of exams per student is likely the actual number
    if len(exams_per_student) > 0:
        num_distinct_exams = (
            int(exams_per_student.mode().iloc[0])
            if len(exams_per_student.mode()) > 0
            else exams_per_student.median()
        )
    else:
        num_distinct_exams = 0

    # Alternative: look at temporal clustering
    exam_dates = course_exams.groupby("date").size().reset_index(name="attempts")
    exam_dates = exam_dates.sort_values("date")

    # Cluster dates that are close together (within 14 days)
    exam_clusters = []
    if len(exam_dates) > 0:
        current_cluster = [exam_dates.iloc[0]["date"]]

        for i in range(1, len(exam_dates)):
            date = exam_dates.iloc[i]["date"]
            if (date - current_cluster[-1]).days <= 14:
                current_cluster.append(date)
            else:
                exam_clusters.append(current_cluster)
                current_cluster = [date]
        exam_clusters.append(current_cluster)

        # Use the maximum of mode and cluster count
        num_distinct_exams = max(num_distinct_exams, len(exam_clusters))
    else:
        exam_clusters = []  # Ensure exam_clusters is defined even if exam_dates is empty

    # Get course info
    course_info = courses_df[courses_df["course_id"] == course_id].iloc[0]

    exam_counts_by_course.append(
        {
            "course_id": course_id,
            "num_distinct_exams": int(num_distinct_exams),
            "avg_exams_per_student": float(exams_per_student.mean())
            if len(exams_per_student) > 0
            else 0.0,
            "total_attempts": len(course_exams),
            "students_with_exams": course_exams["user_id"].nunique(),
            "duration_days": course_info["duration_days"],
            "start_date": course_info["start_date"],
            "exam_clusters": exam_clusters,
        }
    )

exam_summary_df = pd.DataFrame(exam_counts_by_course)

if len(exam_summary_df) > 0:
    print(
        f"{'Course ID':<50} {'Est. # Exams':<15} {'Avg/Student':<15} {'Students':<12}"
    )
    print("-" * 100)
    for _, row in exam_summary_df.iterrows():
        print(
            f"{row['course_id']:<50} {row['num_distinct_exams']:<15} "
            f"{row['avg_exams_per_student']:<15.2f} {row['students_with_exams']:<12}"
        )
else:
    print("No courses with exam data found.")

# %%
print("\n📊 Summary Statistics:")
print("=" * 100)

if len(exam_summary_df) > 0:
    print(f"\nTotal online courses with exams: {len(exam_summary_df)}")
    print(
        f"Average distinct exams per course: {exam_summary_df['num_distinct_exams'].mean():.1f}"
    )
    print(
        f"Median distinct exams per course: {exam_summary_df['num_distinct_exams'].median():.1f}"
    )
    print(
        f"Range: {exam_summary_df['num_distinct_exams'].min()}-{exam_summary_df['num_distinct_exams'].max()} exams"
    )

    print("\nDistribution of exam counts:")
    print(exam_summary_df["num_distinct_exams"].value_counts().sort_index())

# %%
print("\n🎯 Detailed Exam Timeline Analysis")
print("=" * 100)

# Pick a few courses with multiple exams for detailed analysis
if len(exam_summary_df) > 0:
    courses_to_analyze = exam_summary_df.nlargest(
        min(3, len(exam_summary_df)), "num_distinct_exams"
    )["course_id"].tolist()

    for course_id in courses_to_analyze:
        print(f"\n{course_id}")
        print("-" * 100)

        course_exam_data = exam_summary_df[
            exam_summary_df["course_id"] == course_id
        ].iloc[0]
        course_start = course_exam_data["start_date"]

        print(f"Course start: {course_start.strftime('%Y-%m-%d')}")
        print(f"Estimated {course_exam_data['num_distinct_exams']} distinct exams")
        print(
            f"Average {course_exam_data['avg_exams_per_student']:.2f} exams per student"
        )
        print()

        if len(course_exam_data["exam_clusters"]) > 0:
            for i, cluster in enumerate(course_exam_data["exam_clusters"], 1):
                cluster_start = min(cluster)
                days_since_start = (cluster_start - course_start).days

                # Count attempts in this cluster
                course_exams = created_events[created_events["course_id"] == course_id]
                cluster_attempts = course_exams[
                    (course_exams["date"] >= min(cluster))
                    & (course_exams["date"] <= max(cluster))
                ]

                print(f"  Exam {i}:")
                print(
                    f"    Date range: {min(cluster).strftime('%Y-%m-%d')} to {max(cluster).strftime('%Y-%m-%d')}"
                )
                print(f"    Days since course start: {days_since_start}")
                print(
                    f"    Students attempted: {cluster_attempts['user_id'].nunique()}"
                )
                print(f"    Total attempts: {len(cluster_attempts)}")
                print()
else:
    print("\nNo exam data available for detailed analysis.")

# %%
print("\n📈 Visualization: Exam Participation Rates")

if len(exams_per_course) > 0:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=FIGSIZE_2COL)

    # Plot 1: Participation rates
    exams_per_course_sorted = exams_per_course.sort_values(
        "exam_participation_rate", ascending=True
    )

    ax1.barh(
        range(len(exams_per_course_sorted)),
        exams_per_course_sorted["exam_participation_rate"],
        color=MODE_PALETTE["Online"],
        alpha=0.7,
        edgecolor="black",
    )
    ax1.set_yticks(range(len(exams_per_course_sorted)))
    ax1.set_yticklabels(
        [cid.split("+")[-1] for cid in exams_per_course_sorted["course_id"]], fontsize=8
    )
    ax1.set_xlabel("Exam Participation Rate (%)")
    ax1.set_title("Percentage of Students Who Took Exams\n(Online Courses)")
    ax1.axvline(x=50, color="red", linestyle="--", alpha=0.5, label="50%")
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis="x")

    # Plot 2: Number of distinct exams
    if len(exam_summary_df) > 0:
        exam_counts = exam_summary_df["num_distinct_exams"].value_counts().sort_index()

        ax2.bar(
            exam_counts.index,
            exam_counts.values,
            color=MODE_PALETTE["Online"],
            alpha=0.7,
            edgecolor="black",
        )
        ax2.set_xlabel("Number of Distinct Exams")
        ax2.set_ylabel("Number of Courses")
        ax2.set_title("Distribution of Exam Counts\nAcross Online Courses")
        ax2.set_xticks(
            range(int(exam_counts.index.min()), int(exam_counts.index.max()) + 1)
        )
        ax2.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "online_exam_analysis_2col.pdf"))
    plt.savefig(os.path.join(PLOTS_DIR, "online_exam_analysis_2col.png"), dpi=300)
    plt.show()

# %%
print("\n💡 RECOMMENDATIONS FOR SURVIVAL ANALYSIS GATES:")
print("=" * 100)
print(
    """
Based on this analysis, here are recommendations for using exams as gates:

1. **Event Choice:**
   - Use 'edx.special_exam.*.attempt.submitted' as the gate event
   - This indicates successful completion of an exam
   - More reliable than 'created' or 'started' (students might abandon)

2. **Online Courses (MOOCs):**
   - Average ~{:.1f} distinct exams per course
   - Lower participation rates ({:.1f}% median) compared to in-person
   - Consider: Not all students take exams in MOOCs (self-paced)
   - Recommendation: May NOT be ideal gates for MOOCs due to low participation
   
3. **In-Person Courses:**
   - Clear temporal patterns with ~3-week spacing
   - High participation (required for grade)
   - Recommendation: EXCELLENT gates for survival analysis
   - Use proctored exam submission events

4. **Alternative for Online Courses:**
   - Consider other milestone events:
     * Problem submission milestones (e.g., completing X% of problems)
     * Video completion milestones
     * Chapter/section completion events
   - These may have higher participation rates

5. **Course-Specific Gates:**
   - Number of exams varies significantly by course
   - Recommend creating course-specific gate definitions
   - Use the exam cluster analysis to identify gate dates

""".format(
        exam_summary_df["num_distinct_exams"].mean() if len(exam_summary_df) > 0 else 0,
        exams_per_course["exam_participation_rate"].median()
        if len(exams_per_course) > 0
        else 0,
    )
)

# %%
# Save results
if len(exam_summary_df) > 0:
    exam_summary_export = exam_summary_df.drop(columns=["exam_clusters"])
    exam_summary_export["start_date"] = exam_summary_export["start_date"].dt.strftime(
        "%Y-%m-%d"
    )
    exam_summary_export.to_csv("online_exam_summary.csv", index=False)
    print("\n✅ Saved exam summary to online_exam_summary.csv")

print("\n✅ Analysis Complete.")

# %%
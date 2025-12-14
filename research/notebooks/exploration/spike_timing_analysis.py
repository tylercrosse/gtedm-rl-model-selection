# %%
"""
Spike Timing Analysis
=====================

Investigating the timing of major spikes in in-person courses to determine
if they correlate with exams, projects, or other course milestones.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import clickhouse_connect
from datetime import timedelta
from scipy.signal import find_peaks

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
print(f"Saving plots to: {PLOTS_DIR}")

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
print("📊 Fetching in-person course data...")

courses_df = client.query_df(f"""
SELECT
    course_id,
    MIN(toDate(event_time)) as start_date,
    MAX(toDate(event_time)) as end_date
FROM {EVENTS_TABLE}
WHERE course_id != ''
GROUP BY course_id
""")

courses_df["mode"] = courses_df["course_id"].apply(determine_mode)
in_person_courses = courses_df[courses_df["mode"] == "In-Person"]["course_id"].tolist()

print(f"Found {len(in_person_courses)} in-person courses")

# %%
print("\n📈 Fetching daily event counts for in-person courses...")

daily_events_df = client.query_df(f"""
SELECT
    course_id,
    toDate(event_time) as date,
    COUNT(*) as event_count
FROM {EVENTS_TABLE}
WHERE course_id IN ({",".join([f"'{c}'" for c in in_person_courses])})
GROUP BY course_id, date
ORDER BY course_id, date
""")

daily_events_df["date"] = pd.to_datetime(daily_events_df["date"])
print(f"Loaded {len(daily_events_df)} daily records")

# %%
print("\n🔍 Detecting major spikes in each course...")

spike_data = []

for course_id in in_person_courses:
    course_data = daily_events_df[daily_events_df["course_id"] == course_id].copy()
    course_data = course_data.sort_values("date")

    if len(course_data) < 10:
        continue

    # Find peaks using scipy
    # Use prominence to find significant spikes
    event_counts = course_data["event_count"].values
    mean_events = event_counts.mean()
    std_events = event_counts.std()

    # Find peaks that are at least 2 standard deviations above mean
    peaks, properties = find_peaks(
        event_counts,
        prominence=std_events * 1.5,  # Significant peaks
        distance=7,  # At least 7 days apart
    )

    # Get the dates and counts for these peaks
    peak_dates = course_data.iloc[peaks]["date"].values
    peak_counts = course_data.iloc[peaks]["event_count"].values

    for i, (peak_idx, peak_date, peak_count) in enumerate(
        zip(peaks, peak_dates, peak_counts)
    ):
        # Calculate days since course start
        course_start = course_data["date"].min()
        days_since_start = (pd.Timestamp(peak_date) - course_start).days

        # Calculate spacing from previous peak
        if i > 0:
            days_since_prev_peak = (
                pd.Timestamp(peak_date) - pd.Timestamp(peak_dates[i - 1])
            ).days
        else:
            days_since_prev_peak = None

        spike_data.append(
            {
                "course_id": course_id,
                "spike_number": i + 1,
                "date": peak_date,
                "event_count": peak_count,
                "days_since_start": days_since_start,
                "days_since_prev_spike": days_since_prev_peak,
                "prominence": properties["prominences"][i],
                "mean_events": mean_events,
                "std_events": std_events,
                "z_score": (peak_count - mean_events) / std_events
                if std_events > 0
                else 0,
            }
        )

spikes_df = pd.DataFrame(spike_data)
print(f"\nDetected {len(spikes_df)} major spikes across all courses")

# %%
print("\n📊 Spike Spacing Analysis")

# Filter to spikes that have a previous spike
spaced_spikes = spikes_df[spikes_df["days_since_prev_spike"].notna()].copy()

if len(spaced_spikes) > 0:
    print(f"\nSpike spacing statistics (n={len(spaced_spikes)}):")
    print(spaced_spikes["days_since_prev_spike"].describe())

    plt.figure(figsize=FIGSIZE_2COL)
    plt.hist(
        spaced_spikes["days_since_prev_spike"], bins=30, edgecolor="black", alpha=0.7
    )
    plt.axvline(x=7, color="red", linestyle="--", linewidth=2, label="Weekly (7 days)")
    plt.axvline(
        x=14, color="orange", linestyle="--", linewidth=2, label="Bi-weekly (14 days)"
    )
    plt.axvline(
        x=21, color="yellow", linestyle="--", linewidth=2, label="Tri-weekly (21 days)"
    )
    plt.axvline(
        x=spaced_spikes["days_since_prev_spike"].median(),
        color="green",
        linestyle="-",
        linewidth=2,
        label=f"Median ({spaced_spikes['days_since_prev_spike'].median():.1f} days)",
    )
    plt.xlabel("Days Between Spikes")
    plt.ylabel("Frequency")
    plt.title("Distribution of Time Between Major Spikes")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "spike_spacing_distribution_2col.pdf"))
    plt.savefig(os.path.join(PLOTS_DIR, "spike_spacing_distribution_2col.png"), dpi=300)
    plt.show()

# %%
print("\n📅 Spike Timing Relative to Course Start")

plt.figure(figsize=FIGSIZE_2COL)
for course_id in in_person_courses:
    course_spikes = spikes_df[spikes_df["course_id"] == course_id]
    if len(course_spikes) > 0:
        plt.scatter(
            course_spikes["days_since_start"],
            [course_id] * len(course_spikes),
            s=course_spikes["z_score"] * 20,  # Size by z-score
            alpha=0.6,
            color=MODE_PALETTE["In-Person"],
        )

plt.xlabel("Days Since Course Start")
plt.ylabel("Course ID")
plt.title("Major Spike Timing Across Courses\n(Bubble size = spike magnitude)")
plt.grid(True, alpha=0.3, axis="x")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "spike_timing_by_course_2col.pdf"))
plt.savefig(os.path.join(PLOTS_DIR, "spike_timing_by_course_2col.png"), dpi=300)
plt.show()

# %%
print("\n🔬 Investigating Event Types During Spikes")

# For each spike, get the event type breakdown
print("Fetching event type data for spike days...")

spike_event_types = []

for _, spike in spikes_df.iterrows():
    spike_date = pd.Timestamp(spike["date"]).strftime("%Y-%m-%d")

    # Get events for this specific day
    event_types = client.query_df(f"""
    SELECT
        event_type,
        COUNT(*) as count
    FROM {EVENTS_TABLE}
    WHERE course_id = '{spike["course_id"]}'
        AND toDate(event_time) = '{spike_date}'
    GROUP BY event_type
    ORDER BY count DESC
    LIMIT 10
    """)

    for _, row in event_types.iterrows():
        spike_event_types.append(
            {
                "course_id": spike["course_id"],
                "spike_date": spike["date"],
                "spike_number": spike["spike_number"],
                "event_type": row["event_type"],
                "count": row["count"],
                "total_spike_events": spike["event_count"],
            }
        )

spike_events_df = pd.DataFrame(spike_event_types)

# %%
print("\n📊 Top Event Types During Spikes")

# Aggregate across all spikes
top_spike_events = (
    spike_events_df.groupby("event_type")["count"]
    .sum()
    .sort_values(ascending=False)
    .head(15)
)

print("\nMost common event types during major spikes:")
print(top_spike_events)

plt.figure(figsize=FIGSIZE_2COL)
plt.barh(
    range(len(top_spike_events)),
    top_spike_events.values,
    color=MODE_PALETTE["In-Person"],
    alpha=0.7,
    edgecolor="black",
)
plt.yticks(range(len(top_spike_events)), top_spike_events.index)
plt.xlabel("Total Event Count Across All Spikes")
plt.ylabel("Event Type")
plt.title("Event Types Most Common During Major Spikes")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "spike_event_types_2col.pdf"))
plt.savefig(os.path.join(PLOTS_DIR, "spike_event_types_2col.png"), dpi=300)
plt.show()

# %%
print("\n📈 Detailed View: Individual Course Spikes")

# Pick a few courses with the most spikes for detailed analysis
courses_with_most_spikes = (
    spikes_df.groupby("course_id")
    .size()
    .sort_values(ascending=False)
    .head(3)
    .index.tolist()
)

for course_id in courses_with_most_spikes:
    course_data = daily_events_df[daily_events_df["course_id"] == course_id].copy()
    course_spikes = spikes_df[spikes_df["course_id"] == course_id]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=FIGSIZE_2COL)

    # Plot 1: Full timeline with spikes marked
    ax1.plot(
        course_data["date"],
        course_data["event_count"],
        linewidth=1,
        alpha=0.7,
        color="gray",
        label="Daily Events",
    )
    ax1.scatter(
        course_spikes["date"],
        course_spikes["event_count"],
        s=200,
        color="red",
        zorder=5,
        label="Major Spikes",
        marker="^",
    )

    # Annotate spikes with their number and spacing
    for _, spike in course_spikes.iterrows():
        label = f"#{int(spike['spike_number'])}"
        if pd.notna(spike["days_since_prev_spike"]):
            label += f"\n({int(spike['days_since_prev_spike'])}d)"
        ax1.annotate(
            label,
            xy=(spike["date"], spike["event_count"]),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            fontweight="bold",
        )

    ax1.set_xlabel("Date")
    ax1.set_ylabel("Daily Event Count")
    ax1.set_title(f"{course_id}\nMajor Spikes and Spacing")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Spike spacing over time
    if len(course_spikes) > 1:
        spikes_with_spacing = course_spikes[
            course_spikes["days_since_prev_spike"].notna()
        ]
        ax2.plot(
            range(1, len(spikes_with_spacing) + 1),
            spikes_with_spacing["days_since_prev_spike"],
            marker="o",
            linewidth=2,
            markersize=8,
            color=MODE_PALETTE["In-Person"],
        )
        ax2.axhline(y=7, color="red", linestyle="--", alpha=0.5, label="Weekly")
        ax2.axhline(y=14, color="orange", linestyle="--", alpha=0.5, label="Bi-weekly")
        ax2.axhline(y=21, color="yellow", linestyle="--", alpha=0.5, label="Tri-weekly")
        ax2.set_xlabel("Spike Interval Number")
        ax2.set_ylabel("Days Since Previous Spike")
        ax2.set_title("Spacing Between Consecutive Spikes")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    safe_course_id = course_id.replace("/", "_").replace("+", "_").replace(":", "_")
    plt.savefig(
        os.path.join(PLOTS_DIR, f"spike_analysis_{safe_course_id}.pdf"),
        bbox_inches="tight",
    )
    plt.savefig(
        os.path.join(PLOTS_DIR, f"spike_analysis_{safe_course_id}.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.show()

# %%
print("\n🔍 Looking for Exam/Assignment Keywords in Event Types")

# Check if spike events contain keywords like 'exam', 'test', 'quiz', 'assignment', 'project'
keywords = [
    "exam",
    "test",
    "quiz",
    "assignment",
    "project",
    "homework",
    "midterm",
    "final",
]

keyword_events = spike_events_df[
    spike_events_df["event_type"].str.lower().str.contains("|".join(keywords), na=False)
]

if len(keyword_events) > 0:
    print("\n⚠️ Found events with exam/assignment keywords during spikes:")
    keyword_summary = (
        keyword_events.groupby("event_type")["count"].sum().sort_values(ascending=False)
    )
    print(keyword_summary)
else:
    print("\n✓ No obvious exam/assignment keywords found in event types")
    print(
        "  (Spikes may be related to general problem-solving or submission deadlines)"
    )

# %%
print("\n📊 Summary Statistics")

print(f"\nTotal spikes detected: {len(spikes_df)}")
print(f"Courses with spikes: {spikes_df['course_id'].nunique()}")
print(
    f"Average spikes per course: {len(spikes_df) / spikes_df['course_id'].nunique():.1f}"
)

if len(spaced_spikes) > 0:
    print(f"\nSpike spacing:")
    print(f"  Median: {spaced_spikes['days_since_prev_spike'].median():.1f} days")
    print(f"  Mean: {spaced_spikes['days_since_prev_spike'].mean():.1f} days")
    print(f"  Std Dev: {spaced_spikes['days_since_prev_spike'].std():.1f} days")
    print(f"  Min: {spaced_spikes['days_since_prev_spike'].min():.0f} days")
    print(f"  Max: {spaced_spikes['days_since_prev_spike'].max():.0f} days")

# %%
print("\n📋 Saving spike dates to CSV...")

# Create a clean dataframe for export
spikes_export = spikes_df.copy()
spikes_export["date"] = pd.to_datetime(spikes_export["date"]).dt.strftime("%Y-%m-%d")
spikes_export = spikes_export.sort_values(["course_id", "spike_number"])

# Save to CSV
spikes_export.to_csv("spike_dates.csv", index=False)
print("Saved to spike_dates.csv")

# %%
print("\n📅 SPIKE DATES BY COURSE")
print("=" * 100)

for course_id in sorted(spikes_df["course_id"].unique()):
    course_spikes = spikes_df[spikes_df["course_id"] == course_id].sort_values(
        "spike_number"
    )

    print(f"\n{course_id}")
    print("-" * 100)
    print(
        f"{'#':<4} {'Date':<12} {'Events':<10} {'Days Since Start':<18} {'Days Since Prev':<18} {'Z-Score':<10}"
    )
    print("-" * 100)

    for _, spike in course_spikes.iterrows():
        spike_num = int(spike["spike_number"])
        date_str = pd.Timestamp(spike["date"]).strftime("%Y-%m-%d")
        events = int(spike["event_count"])
        days_start = int(spike["days_since_start"])
        days_prev = (
            f"{int(spike['days_since_prev_spike'])}"
            if pd.notna(spike["days_since_prev_spike"])
            else "N/A"
        )
        z_score = f"{spike['z_score']:.2f}"

        print(
            f"{spike_num:<4} {date_str:<12} {events:<10,} {days_start:<18} {days_prev:<18} {z_score:<10}"
        )

print("\n" + "=" * 100)

# %%
print("\n✅ Spike Timing Analysis Complete.")
print("\nGenerated files:")
print("  - spike_spacing_distribution.png")
print("  - spike_timing_by_course.png")
print("  - spike_event_types.png")
print("  - spike_analysis_[course_id].png (for top courses)")
print("  - spike_dates.csv")
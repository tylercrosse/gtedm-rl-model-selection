# %%
"""
Content Density & Overlap Comparison
====================================

Investigates the hypothesis that a single in-person course (e.g., 1T2021a)
corresponds to the content covered in online sections I, II, III, & IV combined.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import clickhouse_connect
from matplotlib_venn import venn2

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

# Target Courses
IN_PERSON_COURSE = "course-v1:GTx+CS1301+1T2021a"
ONLINE_COURSES = [
    "course-v1:GTx+CS1301xI+1T2021",
    "course-v1:GTx+CS1301xII+1T2021",
    "course-v1:GTx+CS1301xIII+1T2021",
    "course-v1:GTx+CS1301xIV+1T2021",
]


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
print("📊 Fetching Content IDs...")


def get_content_ids(course_ids, content_type):
    """
    Fetch unique content IDs for a list of courses.
    content_type: 'problem' or 'video'
    """

    if content_type == "problem":
        event_type_filter = "event_type = 'problem_check'"
        # ClickHouse JSON extraction for problem_id
        # Note: The event field is a JSON string.
        # problem_id is usually top-level in the event structure for problem_check
        # But sometimes it's in the event_type or elsewhere.
        # For 'problem_check', the 'problem_id' is a key in the event JSON.
        id_extraction = "JSONExtractString(event_json, 'problem_id')"

    elif content_type == "video":
        event_type_filter = "event_type = 'play_video'"
        # For play_video, the video ID is usually 'id' in the event JSON
        id_extraction = "JSONExtractString(event_json, 'id')"
    else:
        raise ValueError("Invalid content_type")

    query = f"""
    SELECT
        course_id,
        {id_extraction} as content_id,
        count(*) as interaction_count
    FROM {EVENTS_TABLE}
    WHERE course_id IN ({",".join([f"'{c}'" for c in course_ids])})
      AND {event_type_filter}
    GROUP BY course_id, content_id
    HAVING content_id != ''
    """

    return client.query_df(query)


# Fetch Data
all_courses = [IN_PERSON_COURSE] + ONLINE_COURSES
problems_df = get_content_ids(all_courses, "problem")
videos_df = get_content_ids(all_courses, "video")

print(f"Fetched {len(problems_df)} problem records and {len(videos_df)} video records.")

# %%
print("\n🔍 Analyzing Overlap...")


def analyze_overlap(df, content_label):
    print(f"\n--- {content_label} Analysis ---")

    # In-Person Set
    in_person_ids = set(df[df["course_id"] == IN_PERSON_COURSE]["content_id"])

    # Online Set (Union of all 4 sections)
    online_ids = set(df[df["course_id"].isin(ONLINE_COURSES)]["content_id"])

    # Intersection
    intersection = in_person_ids.intersection(online_ids)

    # Metrics
    len_ip = len(in_person_ids)
    len_online = len(online_ids)
    len_inter = len(intersection)

    print(f"In-Person Unique {content_label}s: {len_ip}")
    print(f"Online (Combined) Unique {content_label}s: {len_online}")
    print(f"Overlapping {content_label}s: {len_inter}")

    if len_ip > 0:
        print(f"Coverage (In-Person covered by Online): {len_inter / len_ip:.1%}")
    if len_online > 0:
        print(f"Coverage (Online covered by In-Person): {len_inter / len_online:.1%}")

    # Jaccard Similarity
    union_len = len(in_person_ids.union(online_ids))
    if union_len > 0:
        print(f"Jaccard Similarity: {len_inter / union_len:.1%}")

    # Visualization - Venn Diagram
    plt.figure(figsize=FIGSIZE_2COL)
    venn2([in_person_ids, online_ids], set_labels=("In-Person", "Online (Combined)"))
    plt.title(f"{content_label} Overlap\n{IN_PERSON_COURSE} vs Online 2021 Sections")
    plt.savefig(os.path.join(PLOTS_DIR, f"{content_label.lower()}_overlap_venn_2col.pdf"))
    plt.savefig(os.path.join(PLOTS_DIR, f"{content_label.lower()}_overlap_venn_2col.png"))
    plt.show()

    return in_person_ids, online_ids


# Run Analysis
ip_probs, online_probs = analyze_overlap(problems_df, "Problem")
ip_videos, online_videos = analyze_overlap(videos_df, "Video")

# %%
print("\n📊 Content Density Comparison...")

# Compare counts per online section vs in-person
# We want to see if In-Person Count ≈ Sum(Online Counts)


def plot_content_counts(df, content_label):
    counts = df.groupby("course_id")["content_id"].nunique().reset_index()
    counts.columns = ["course_id", "count"]

    # Add a 'Sum of Online' row for comparison
    online_sum = counts[counts["course_id"].isin(ONLINE_COURSES)]["count"].sum()

    # Plotting
    plt.figure(figsize=FIGSIZE_2COL)

    # Prepare data for plotting
    plot_data = counts.copy()
    # Shorten course names for display
    plot_data["short_name"] = plot_data["course_id"].apply(
        lambda x: x.split("+")[-1] if "+" in x else x
    )

    # Add Sum bar
    sum_row = pd.DataFrame(
        {
            "course_id": ["Online Sum"],
            "count": [online_sum],
            "short_name": ["Online Sum"],
        }
    )
    plot_data = pd.concat([plot_data, sum_row], ignore_index=True)

    # Color coding
    colors = [
        "grey"
        if "Sum" in x
        else (MODE_PALETTE["In-Person"] if "1T2021a" in x else MODE_PALETTE["Online"])
        for x in plot_data["course_id"]
    ]

    sns.barplot(x="short_name", y="count", data=plot_data, palette=colors)
    plt.title(f"Unique {content_label} Count per Course")
    plt.ylabel(f"Number of Unique {content_label}s")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(
        os.path.join(PLOTS_DIR, f"{content_label.lower()}_counts_comparison.pdf")
    )
    plt.savefig(
        os.path.join(PLOTS_DIR, f"{content_label.lower()}_counts_comparison.png")
    )
    plt.show()


plot_content_counts(problems_df, "Problem")
plot_content_counts(videos_df, "Video")

# %%
print("\n✅ Analysis Complete.")
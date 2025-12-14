# %%
"""
Learner Trajectory Analysis
===========================

Visualizes how individual learners progress through an online course.
Infers the "canonical" order of content based on population median interaction times.
"""

import os
import pandas as pd
import numpy as np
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

# Target Course
TARGET_COURSE = "course-v1:GTx+CS1301xI+1T2021"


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
print(f"📊 Inferring Content Order for {TARGET_COURSE}...")

# 1. Get all content items and their median interaction times
# This establishes the "Canonical Path"
content_order_query = f"""
SELECT
    content_id,
    content_type,
    median(toUnixTimestamp(event_time)) as median_time,
    count(*) as interaction_count
FROM (
    SELECT
        JSONExtractString(event_json, 'problem_id') as content_id,
        'problem' as content_type,
        event_time
    FROM {EVENTS_TABLE}
    WHERE course_id = '{TARGET_COURSE}' 
      AND event_type = 'problem_check'
    
    UNION ALL
    
    SELECT
        JSONExtractString(event_json, 'id') as content_id,
        'video' as content_type,
        event_time
    FROM {EVENTS_TABLE}
    WHERE course_id = '{TARGET_COURSE}' 
      AND event_type = 'play_video'
)
WHERE content_id != ''
GROUP BY content_id, content_type
HAVING interaction_count > 50  -- Filter out rare/test content
ORDER BY median_time
"""

content_df = client.query_df(content_order_query)

# Assign Rank (0 to 1, representing 0% to 100% of course)
content_df["rank_abs"] = range(len(content_df))
content_df["rank_norm"] = content_df["rank_abs"] / (len(content_df) - 1)

print(f"Identified {len(content_df)} content items (Problems + Videos).")
print(content_df.head())

# Create a map for quick lookup
content_map = content_df.set_index("content_id")["rank_norm"].to_dict()

# %%
print("\n👥 Selecting Sample Students...")

# Get a diverse sample of students based on total activity
# We want some who did a lot, some who did a little
student_sample_query = f"""
SELECT
    user_id,
    count(*) as event_count,
    min(event_time) as start_time,
    max(event_time) as end_time,
    dateDiff('day', min(event_time), max(event_time)) as active_days
FROM {EVENTS_TABLE}
WHERE course_id = '{TARGET_COURSE}'
GROUP BY user_id
HAVING event_count > 10
ORDER BY rand()
LIMIT 200
"""

students_df = client.query_df(student_sample_query)
print(f"Selected {len(students_df)} students for analysis.")

# Stratify sample for plotting (Top 10, Middle 10, Bottom 10 by event count)
students_df = students_df.sort_values("event_count", ascending=False)
top_students = students_df.head(10)["user_id"].tolist()
mid_students = students_df.iloc[len(students_df) // 2 - 5 : len(students_df) // 2 + 5][
    "user_id"
].tolist()
bottom_students = students_df.tail(10)["user_id"].tolist()

sample_user_ids = top_students + mid_students + bottom_students

# %%
print("\n📈 Fetching Trajectories...")

# Fetch events for sampled users
users_str = ",".join([str(uid) for uid in sample_user_ids])
trajectories_query = f"""
SELECT
    user_id,
    event_time,
    event_type,
    JSONExtractString(event_json, 'problem_id') as problem_id,
    JSONExtractString(event_json, 'id') as video_id
FROM {EVENTS_TABLE}
WHERE course_id = '{TARGET_COURSE}'
  AND user_id IN ({users_str})
  AND (event_type = 'problem_check' OR event_type = 'play_video')
ORDER BY user_id, event_time
"""

traj_df = client.query_df(trajectories_query)


# Map events to content rank
def get_rank(row):
    cid = row["problem_id"] if row["problem_id"] else row["video_id"]
    return content_map.get(cid, np.nan)


traj_df["content_rank"] = traj_df.apply(get_rank, axis=1)
traj_df = traj_df.dropna(subset=["content_rank"])

# Normalize time (Days since student start)
# We need student start times from the students_df
start_time_map = students_df.set_index("user_id")["start_time"].to_dict()
traj_df["start_time"] = traj_df["user_id"].map(start_time_map)
traj_df["days_since_start"] = (
    pd.to_datetime(traj_df["event_time"]) - pd.to_datetime(traj_df["start_time"])
).dt.total_seconds() / (24 * 3600)

print(f"Processed {len(traj_df)} events for plotting.")

# %%
print("\n🎨 Visualizing Trajectories...")


def plot_group(user_ids, group_name, color):
    plt.figure(figsize=FIGSIZE_2COL)

    for uid in user_ids:
        user_data = traj_df[traj_df["user_id"] == uid]
        if len(user_data) > 0:
            # Sort by time
            user_data = user_data.sort_values("days_since_start")

            # Plot line
            plt.plot(
                user_data["days_since_start"],
                user_data["content_rank"],
                marker=".",
                markersize=2,
                alpha=0.6,
                linewidth=1,
                label=f"User {uid}",
            )

            # Mark end point
            plt.scatter(
                user_data["days_since_start"].iloc[-1],
                user_data["content_rank"].iloc[-1],
                color="black",
                s=20,
                zorder=5,
            )

    plt.title(f"Learner Trajectories: {group_name}\n({TARGET_COURSE})")
    plt.xlabel("Days Since First Activity")
    plt.ylabel("Course Progress (0 = Start, 1 = End)")
    plt.ylim(-0.05, 1.05)
    plt.grid(True, alpha=0.3)

    # Add diagonal reference line (Steady progress over 100 days)
    plt.plot([0, 100], [0, 1], "k--", alpha=0.2, label="Steady Pace")

    plt.tight_layout()
    base_filename = f"trajectories_{group_name.lower().replace(' ', '_')}"
    plt.savefig(os.path.join(PLOTS_DIR, f"{base_filename}_2col.pdf"))
    plt.savefig(os.path.join(PLOTS_DIR, f"{base_filename}_2col.png"), dpi=300)
    plt.show()
    print(f"Saved {base_filename}.pdf and {base_filename}.png")


# Plot the three groups
plot_group(top_students, "High Activity Learners", "green")
plot_group(mid_students, "Moderate Activity Learners", "blue")
plot_group(bottom_students, "Low Activity Learners", "red")

# %%
print("\n✅ Analysis Complete.")
# %%
"""
Sankey Flow Analysis
====================

Visualizes the flow of students through the sequence of online courses (I -> II -> III -> IV).
Tracks progress milestones (Start, 25%, 50%, 75%, Complete) within each course.
"""

import os
import pandas as pd
import plotly.graph_objects as go
import clickhouse_connect

# Configuration
CLICKHOUSE_HOST = os.getenv("CLICKHOUSE_HOST", "localhost")
CLICKHOUSE_PORT = int(os.getenv("CLICKHOUSE_PORT", "8123"))
CLICKHOUSE_USER = os.getenv("CLICKHOUSE_USER", "default")
CLICKHOUSE_PASSWORD = os.getenv("CLICKHOUSE_PASSWORD", "your_secure_password")
EVENTS_TABLE = "edx_analytics.events"

# Output Directory for Plots
PLOTS_DIR = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

# Course Sequence (2021 Cohort)
COURSE_SEQUENCE = [
    "course-v1:GTx+CS1301xI+1T2021",
    "course-v1:GTx+CS1301xII+1T2021",
    "course-v1:GTx+CS1301xIII+1T2021",
    "course-v1:GTx+CS1301xIV+1T2021",
]

SHORT_NAMES = ["Part I", "Part II", "Part III", "Part IV"]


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
print("📊 Establishing Content Baselines...")

# Get total unique content items (problems + videos) per course
# We use this to calculate % progress
content_counts_query = f"""
SELECT
    course_id,
    count(distinct content_id) as total_items
FROM (
    SELECT
        course_id,
        JSONExtractString(event_json, 'problem_id') as content_id
    FROM {EVENTS_TABLE}
    WHERE course_id IN ({",".join([f"'{c}'" for c in COURSE_SEQUENCE])})
      AND event_type = 'problem_check'
    
    UNION ALL
    
    SELECT
        course_id,
        JSONExtractString(event_json, 'id') as content_id
    FROM {EVENTS_TABLE}
    WHERE course_id IN ({",".join([f"'{c}'" for c in COURSE_SEQUENCE])})
      AND event_type = 'play_video'
)
WHERE content_id != ''
GROUP BY course_id
"""

baselines_df = client.query_df(content_counts_query)
baselines = baselines_df.set_index("course_id")["total_items"].to_dict()

print("Total Content Items per Course:")
for c, count in baselines.items():
    print(f"  {c}: {count}")

# %%
print("\n👥 Tracking Student Progress...")

# Get unique content count per student per course
# We only care about students who started Part I
student_progress_query = f"""
SELECT
    user_id,
    course_id,
    count(distinct content_id) as items_completed
FROM (
    SELECT
        user_id,
        course_id,
        JSONExtractString(event_json, 'problem_id') as content_id
    FROM {EVENTS_TABLE}
    WHERE course_id IN ({",".join([f"'{c}'" for c in COURSE_SEQUENCE])})
      AND event_type = 'problem_check'
    
    UNION ALL
    
    SELECT
        user_id,
        course_id,
        JSONExtractString(event_json, 'id') as content_id
    FROM {EVENTS_TABLE}
    WHERE course_id IN ({",".join([f"'{c}'" for c in COURSE_SEQUENCE])})
      AND event_type = 'play_video'
)
WHERE content_id != ''
GROUP BY user_id, course_id
"""

progress_df = client.query_df(student_progress_query)

# Pivot to get one row per student
# Columns: items_completed_I, items_completed_II, ...
pivot_df = progress_df.pivot(
    index="user_id", columns="course_id", values="items_completed"
).fillna(0)

# Filter: Must have at least some activity in Part I to be in the cohort
if COURSE_SEQUENCE[0] in pivot_df.columns:
    pivot_df = pivot_df[pivot_df[COURSE_SEQUENCE[0]] > 0]
else:
    print("⚠️ No data found for Part I. Exiting.")
    exit()

print(f"Tracking {len(pivot_df)} students who started Part I.")

# %%
print("\n🔄 Constructing Sankey Data...")

# Define States
# For each course: Start -> 25% -> 50% -> 75% -> Complete
MILESTONES = [0, 0.25, 0.50, 0.75, 0.90]
MILESTONE_LABELS = ["Start", ">25%", ">50%", ">75%", "Complete"]

# Create Node List
nodes = []
node_indices = {}  # Map "Part I - 25%" -> index


# Helper to add node
def get_node_index(name):
    if name not in node_indices:
        node_indices[name] = len(nodes)
        nodes.append(name)
    return node_indices[name]


# Add Dropout nodes for each course
for short_name in SHORT_NAMES:
    get_node_index(f"Dropout ({short_name})")

# Build Links
links = {"source": [], "target": [], "value": []}


def add_link(src, tgt, val):
    if val > 0:
        links["source"].append(get_node_index(src))
        links["target"].append(get_node_index(tgt))
        links["value"].append(val)


# Process each student
# To make this efficient, we'll categorize students into their "Max State" for each course
# and then aggregate flow.

# 1. Determine Max Milestone reached for each course
milestone_cols = []
for i, course_id in enumerate(COURSE_SEQUENCE):
    short_name = SHORT_NAMES[i]
    total = baselines.get(course_id, 1)

    # Calculate % progress
    pct_col = f"{short_name}_pct"
    pivot_df[pct_col] = pivot_df[course_id] / total

    # Determine max milestone index (0 to 4)
    # -1 means didn't start (pct = 0)
    # 0 means started but < 25%
    # 4 means > 90%

    def get_milestone_idx(pct):
        if pct <= 0:
            return -1
        if pct < 0.25:
            return 0
        if pct < 0.50:
            return 1
        if pct < 0.75:
            return 2
        if pct < 0.90:
            return 3
        return 4

    pivot_df[f"{short_name}_state"] = pivot_df[pct_col].apply(get_milestone_idx)

# 2. Aggregate Flows
# The flow is:
# Part I Start -> Part I 25% -> ... -> Part I Complete -> Part II Start -> ...

# We iterate through the sequence of ALL nodes
# Sequence:
# I_Start -> I_25 -> I_50 -> I_75 -> I_Comp -> II_Start -> ...

for i, course_id in enumerate(COURSE_SEQUENCE):
    short_name = SHORT_NAMES[i]
    state_col = f"{short_name}_state"

    # Internal Course Flow
    # Start -> 25%
    # Students who reached at least state 0 (Start)
    count_start = len(pivot_df[pivot_df[state_col] >= 0])
    # Students who reached at least state 1 (25%)
    count_25 = len(pivot_df[pivot_df[state_col] >= 1])
    # Dropout at Start (Started but didn't reach 25%)
    dropout_start = count_start - count_25

    add_link(f"{short_name} Start", f"{short_name} >25%", count_25)
    add_link(f"{short_name} Start", f"Dropout ({short_name})", dropout_start)

    # 25% -> 50%
    count_50 = len(pivot_df[pivot_df[state_col] >= 2])
    dropout_25 = count_25 - count_50
    add_link(f"{short_name} >25%", f"{short_name} >50%", count_50)
    add_link(f"{short_name} >25%", f"Dropout ({short_name})", dropout_25)

    # 50% -> 75%
    count_75 = len(pivot_df[pivot_df[state_col] >= 3])
    dropout_50 = count_50 - count_75
    add_link(f"{short_name} >50%", f"{short_name} >75%", count_75)
    add_link(f"{short_name} >50%", f"Dropout ({short_name})", dropout_50)

    # 75% -> Complete
    count_comp = len(pivot_df[pivot_df[state_col] >= 4])
    dropout_75 = count_75 - count_comp
    add_link(f"{short_name} >75%", f"{short_name} Complete", count_comp)
    add_link(f"{short_name} >75%", f"Dropout ({short_name})", dropout_75)

    # Complete -> Next Course Start
    if i < len(COURSE_SEQUENCE) - 1:
        next_short_name = SHORT_NAMES[i + 1]
        next_state_col = f"{next_short_name}_state"

        # Students who Completed Current AND Started Next
        # Note: A student could complete I and NOT start II.
        # Or complete I and start II.

        # We filter for students who reached state 4 in Current
        completers = pivot_df[pivot_df[state_col] >= 4]

        # Of these, how many started Next? (state >= 0)
        continued = len(completers[completers[next_state_col] >= 0])
        stopped = len(completers) - continued

        add_link(f"{short_name} Complete", f"{next_short_name} Start", continued)
        add_link(f"{short_name} Complete", f"Dropout ({short_name})", stopped)

# %%
print("\n🎨 Generating Plot...")

# Define colors
# Base colors for each course
course_colors = [
    "rgba(31, 119, 180, 0.8)",  # Blue
    "rgba(255, 127, 14, 0.8)",  # Orange
    "rgba(44, 160, 44, 0.8)",  # Green
    "rgba(214, 39, 40, 0.8)",  # Red
]
dropout_color = "rgba(200, 200, 200, 0.4)"

node_colors = []
for node in nodes:
    if "Dropout" in node:
        node_colors.append(dropout_color)
    elif "Part I" in node:
        node_colors.append(course_colors[0])
    elif "Part II" in node:
        node_colors.append(course_colors[1])
    elif "Part III" in node:
        node_colors.append(course_colors[2])
    elif "Part IV" in node:
        node_colors.append(course_colors[3])
    else:
        node_colors.append("gray")

fig = go.Figure(
    data=[
        go.Sankey(
            node=dict(
                pad=15,
                thickness=20,
                line=dict(color="black", width=0.5),
                label=nodes,
                color=node_colors,
            ),
            link=dict(
                source=links["source"], target=links["target"], value=links["value"]
            ),
        )
    ]
)

fig.update_layout(
    title_text="Student Flow & Retention: CS1301 Online Sequence (2021)", font_size=10
)

output_path = os.path.join(PLOTS_DIR, "student_flow_sankey.html")
fig.write_html(output_path)
print(f"✅ Saved interactive plot to: {output_path}")

# Also save static image for preview
static_path = os.path.join(PLOTS_DIR, "student_flow_sankey.png")
fig.write_image(static_path)
print(f"✅ Saved static image to: {static_path}")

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
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
PLOTS_DIR = os.path.join(REPO_ROOT, "report", "figures")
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
baselines_df = client.query_df(f"""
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
""")
baselines = baselines_df.set_index("course_id")["total_items"].to_dict()

print("Total Content Items per Course:")
for c, count in baselines.items():
    print(f"  {c}: {count}")

# %%
print("\n👥 Tracking Student Progress...")

# Get unique content count per student per course
# We only care about students who started Part I
progress_df = client.query_df(f"""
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
""")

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


# Single Dropout node for all courses
get_node_index("Dropout")

# Build Links
links = {"source": [], "target": [], "value": [], "color": []}


def get_link_color(src, tgt):
    """Use course color for course-to-course flow and muted gray for dropouts."""
    if "Dropout" in tgt:
        return "rgba(160, 160, 160, 0.25)"
    if "Part I" in src:
        return "rgba(31, 119, 180, 0.35)"
    if "Part II" in src:
        return "rgba(255, 127, 14, 0.35)"
    if "Part III" in src:
        return "rgba(44, 160, 44, 0.35)"
    if "Part IV" in src:
        return "rgba(214, 39, 40, 0.35)"
    return "rgba(120, 120, 120, 0.25)"


def add_link(src, tgt, val):
    if val > 0:
        links["source"].append(get_node_index(src))
        links["target"].append(get_node_index(tgt))
        links["value"].append(val)
        links["color"].append(get_link_color(src, tgt))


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
    add_link(f"{short_name} Start", "Dropout", dropout_start)

    # 25% -> 50%
    count_50 = len(pivot_df[pivot_df[state_col] >= 2])
    dropout_25 = count_25 - count_50
    add_link(f"{short_name} >25%", f"{short_name} >50%", count_50)
    add_link(f"{short_name} >25%", "Dropout", dropout_25)

    # 50% -> 75%
    count_75 = len(pivot_df[pivot_df[state_col] >= 3])
    dropout_50 = count_50 - count_75
    add_link(f"{short_name} >50%", f"{short_name} >75%", count_75)
    add_link(f"{short_name} >50%", "Dropout", dropout_50)

    # 75% -> Complete
    count_comp = len(pivot_df[pivot_df[state_col] >= 4])
    dropout_75 = count_75 - count_comp
    add_link(f"{short_name} >75%", f"{short_name} Complete", count_comp)
    add_link(f"{short_name} >75%", "Dropout", dropout_75)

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
        add_link(f"{short_name} Complete", "Dropout", stopped)

# %%
print("\n🎨 Generating Focused Sankey Diagrams...")

# Define colors
course_colors = [
    "rgba(31, 119, 180, 0.85)",  # Blue
    "rgba(255, 127, 14, 0.85)",  # Orange
    "rgba(44, 160, 44, 0.85)",  # Green
    "rgba(214, 39, 40, 0.85)",  # Red
]
dropout_color = "rgba(200, 200, 200, 0.35)"


# %%
# 1. PER-COURSE FUNNELS
# Create individual Sankey for each course showing Start → 25% → 50% → 75% → Complete
print("\n📊 Creating Per-Course Funnel Diagrams...")

for i, course_id in enumerate(COURSE_SEQUENCE):
    short_name = SHORT_NAMES[i]
    state_col = f"{short_name}_state"
    color = course_colors[i]

    # Build nodes and links for this course only
    course_nodes = []
    course_node_indices = {}

    def get_course_node_index(name):
        if name not in course_node_indices:
            course_node_indices[name] = len(course_nodes)
            course_nodes.append(name)
        return course_node_indices[name]

    # Add dropout node
    get_course_node_index("Dropout")

    # Build links
    course_links = {"source": [], "target": [], "value": [], "color": []}

    def add_course_link(src, tgt, val):
        if val > 0:
            course_links["source"].append(get_course_node_index(src))
            course_links["target"].append(get_course_node_index(tgt))
            course_links["value"].append(val)
            # Use course color for progression, gray for dropout
            if "Dropout" in tgt:
                course_links["color"].append("rgba(160, 160, 160, 0.25)")
            else:
                course_links["color"].append(color.replace("0.85", "0.35"))

    # Calculate flows
    count_start = len(pivot_df[pivot_df[state_col] >= 0])
    count_25 = len(pivot_df[pivot_df[state_col] >= 1])
    count_50 = len(pivot_df[pivot_df[state_col] >= 2])
    count_75 = len(pivot_df[pivot_df[state_col] >= 3])
    count_comp = len(pivot_df[pivot_df[state_col] >= 4])

    # Add links
    add_course_link("Start", ">25%", count_25)
    add_course_link("Start", "Dropout", count_start - count_25)

    add_course_link(">25%", ">50%", count_50)
    add_course_link(">25%", "Dropout", count_25 - count_50)

    add_course_link(">50%", ">75%", count_75)
    add_course_link(">50%", "Dropout", count_50 - count_75)

    add_course_link(">75%", "Complete", count_comp)
    add_course_link(">75%", "Dropout", count_75 - count_comp)

    # Create node colors
    course_node_colors = []
    for node in course_nodes:
        if "Dropout" in node:
            course_node_colors.append(dropout_color)
        else:
            course_node_colors.append(color)

    # Create figure
    fig = go.Figure(
        data=[
            go.Sankey(
                arrangement="snap",
                node=dict(
                    pad=20,
                    thickness=20,
                    line=dict(color="rgba(50,50,50,0.4)", width=0.8),
                    label=course_nodes,
                    color=course_node_colors,
                    align="center",
                    hovertemplate="%{label}<br>%{value} students<extra></extra>",
                ),
                link=dict(
                    source=course_links["source"],
                    target=course_links["target"],
                    value=course_links["value"],
                    color=course_links["color"],
                    hovertemplate="From %{source.label} to %{target.label}: %{value} students<extra></extra>",
                ),
            )
        ]
    )

    fig.update_layout(
        title_text=f"Student Progression Funnel: {short_name} (2021)",
        font=dict(size=12),
        width=900,
        height=500,
        margin=dict(l=20, r=20, t=60, b=20),
    )

    # Calculate node values (sum of incoming flows)
    node_values = {}
    for node in course_nodes:
        node_values[node] = 0

    # Add outgoing flows to source nodes
    for idx, src_idx in enumerate(course_links["source"]):
        node_name = course_nodes[src_idx]
        if node_name not in node_values:
            node_values[node_name] = 0
        node_values[node_name] += course_links["value"][idx]

    # Print node values
    print(f"\n  {short_name} Node Values:")
    for node in course_nodes:
        if node != "Dropout":
            print(f"    {node}: {node_values.get(node, 0):,} students")

    # Save HTML and PNG
    html_path = os.path.join(
        PLOTS_DIR, f"funnel_{short_name.lower().replace(' ', '_')}.html"
    )
    png_path = os.path.join(
        PLOTS_DIR, f"funnel_{short_name.lower().replace(' ', '_')}.png"
    )
    fig.write_html(html_path)
    fig.write_image(png_path)
    print(f"  ✅ Saved {short_name} funnel to: {html_path} and {png_path}")


# %%
# 2. COURSE-TO-COURSE TRANSITIONS
# Simplified diagram showing: Complete I → Start II → Complete II → Start III, etc.
print("\n🔄 Creating Course-to-Course Transition Diagram...")

trans_nodes = []
trans_node_indices = {}


def get_trans_node_index(name):
    if name not in trans_node_indices:
        trans_node_indices[name] = len(trans_nodes)
        trans_nodes.append(name)
    return trans_node_indices[name]


# Add dropout node
get_trans_node_index("Dropout")

trans_links = {"source": [], "target": [], "value": [], "color": []}


def add_trans_link(src, tgt, val, src_course_idx):
    if val > 0:
        trans_links["source"].append(get_trans_node_index(src))
        trans_links["target"].append(get_trans_node_index(tgt))
        trans_links["value"].append(val)
        # Use source course color
        if "Dropout" in tgt:
            trans_links["color"].append("rgba(160, 160, 160, 0.25)")
        else:
            trans_links["color"].append(
                course_colors[src_course_idx].replace("0.85", "0.35")
            )


# Build transition flows
for i, course_id in enumerate(COURSE_SEQUENCE):
    short_name = SHORT_NAMES[i]
    state_col = f"{short_name}_state"

    # Count completers
    count_comp = len(pivot_df[pivot_df[state_col] >= 4])

    if i < len(COURSE_SEQUENCE) - 1:
        # Transition to next course
        next_short_name = SHORT_NAMES[i + 1]
        next_state_col = f"{next_short_name}_state"

        completers = pivot_df[pivot_df[state_col] >= 4]
        continued = len(completers[completers[next_state_col] >= 0])
        stopped = len(completers) - continued

        add_trans_link(
            f"{short_name} Complete", f"{next_short_name} Start", continued, i
        )
        add_trans_link(f"{short_name} Complete", "Dropout", stopped, i)

# Create node colors
trans_node_colors = []
for node in trans_nodes:
    if "Dropout" in node:
        trans_node_colors.append(dropout_color)
    elif "Part I" in node:
        trans_node_colors.append(course_colors[0])
    elif "Part II" in node:
        trans_node_colors.append(course_colors[1])
    elif "Part III" in node:
        trans_node_colors.append(course_colors[2])
    elif "Part IV" in node:
        trans_node_colors.append(course_colors[3])
    else:
        trans_node_colors.append("gray")

fig = go.Figure(
    data=[
        go.Sankey(
            arrangement="snap",
            node=dict(
                pad=20,
                thickness=20,
                line=dict(color="rgba(50,50,50,0.4)", width=0.8),
                label=trans_nodes,
                color=trans_node_colors,
                align="center",
                hovertemplate="%{label}<br>%{value} students<extra></extra>",
            ),
            link=dict(
                source=trans_links["source"],
                target=trans_links["target"],
                value=trans_links["value"],
                color=trans_links["color"],
                hovertemplate="From %{source.label} to %{target.label}: %{value} students<extra></extra>",
            ),
        )
    ]
)

fig.update_layout(
    title_text="Course-to-Course Transitions: CS1301 Sequence (2021)",
    font=dict(size=12),
    width=1100,
    height=600,
    margin=dict(l=20, r=20, t=60, b=20),
)

# Calculate and print node values
node_values = {}
for node in trans_nodes:
    node_values[node] = 0

for idx, src_idx in enumerate(trans_links["source"]):
    node_name = trans_nodes[src_idx]
    node_values[node_name] += trans_links["value"][idx]

print("\nCourse-to-Course Transition Node Values:")
for node in trans_nodes:
    if node != "Dropout":
        print(f"  {node}: {node_values.get(node, 0):,} students")

html_path = os.path.join(PLOTS_DIR, "course_transitions.html")
png_path = os.path.join(PLOTS_DIR, "course_transitions.png")
fig.write_html(html_path)
fig.write_image(png_path)
print(f"\n✅ Saved course transitions to: {html_path} and {png_path}")


# %%
# 3. AGGREGATE VIEW
# Simplified milestones: Start → 50% → Complete across all courses
print("\n📈 Creating Aggregate View Diagram...")

agg_nodes = []
agg_node_indices = {}


def get_agg_node_index(name):
    if name not in agg_node_indices:
        agg_node_indices[name] = len(agg_nodes)
        agg_nodes.append(name)
    return agg_node_indices[name]


# Add dropout node
get_agg_node_index("Dropout")

agg_links = {"source": [], "target": [], "value": [], "color": []}


def add_agg_link(src, tgt, val, src_course_idx):
    if val > 0:
        agg_links["source"].append(get_agg_node_index(src))
        agg_links["target"].append(get_agg_node_index(tgt))
        agg_links["value"].append(val)
        # Use source course color
        if "Dropout" in tgt:
            agg_links["color"].append("rgba(160, 160, 160, 0.25)")
        else:
            agg_links["color"].append(
                course_colors[src_course_idx].replace("0.85", "0.35")
            )


# Build aggregate flows with simplified milestones
for i, course_id in enumerate(COURSE_SEQUENCE):
    short_name = SHORT_NAMES[i]
    state_col = f"{short_name}_state"

    # Simplified: Start, >50%, Complete
    count_start = len(pivot_df[pivot_df[state_col] >= 0])
    count_50 = len(pivot_df[pivot_df[state_col] >= 2])  # state 2 = >50%
    count_comp = len(pivot_df[pivot_df[state_col] >= 4])

    # Start → >50%
    add_agg_link(f"{short_name} Start", f"{short_name} >50%", count_50, i)
    add_agg_link(f"{short_name} Start", "Dropout", count_start - count_50, i)

    # >50% → Complete
    add_agg_link(f"{short_name} >50%", f"{short_name} Complete", count_comp, i)
    add_agg_link(f"{short_name} >50%", "Dropout", count_50 - count_comp, i)

    # Complete → Next Start
    if i < len(COURSE_SEQUENCE) - 1:
        next_short_name = SHORT_NAMES[i + 1]
        next_state_col = f"{next_short_name}_state"

        completers = pivot_df[pivot_df[state_col] >= 4]
        continued = len(completers[completers[next_state_col] >= 0])
        stopped = len(completers) - continued

        add_agg_link(f"{short_name} Complete", f"{next_short_name} Start", continued, i)
        add_agg_link(f"{short_name} Complete", "Dropout", stopped, i)

# Create node colors
agg_node_colors = []
for node in agg_nodes:
    if "Dropout" in node:
        agg_node_colors.append(dropout_color)
    elif "Part I" in node:
        agg_node_colors.append(course_colors[0])
    elif "Part II" in node:
        agg_node_colors.append(course_colors[1])
    elif "Part III" in node:
        agg_node_colors.append(course_colors[2])
    elif "Part IV" in node:
        agg_node_colors.append(course_colors[3])
    else:
        agg_node_colors.append("gray")

fig = go.Figure(
    data=[
        go.Sankey(
            arrangement="snap",
            node=dict(
                pad=20,
                thickness=16,
                line=dict(color="rgba(50,50,50,0.4)", width=0.8),
                label=agg_nodes,
                color=agg_node_colors,
                align="center",
                hovertemplate="%{label}<br>%{value} students<extra></extra>",
            ),
            link=dict(
                source=agg_links["source"],
                target=agg_links["target"],
                value=agg_links["value"],
                color=agg_links["color"],
                hovertemplate="From %{source.label} to %{target.label}: %{value} students<extra></extra>",
            ),
        )
    ]
)

fig.update_layout(
    title_text="Aggregate Student Flow: CS1301 Sequence (2021) - Simplified",
    font=dict(size=12),
    width=1300,
    height=700,
    margin=dict(l=20, r=20, t=60, b=20),
)

# Calculate and print node values
node_values = {}
for node in agg_nodes:
    node_values[node] = 0

for idx, src_idx in enumerate(agg_links["source"]):
    node_name = agg_nodes[src_idx]
    node_values[node_name] += agg_links["value"][idx]

print("\nAggregate View Node Values:")
for node in agg_nodes:
    if node != "Dropout":
        print(f"  {node}: {node_values.get(node, 0):,} students")

html_path = os.path.join(PLOTS_DIR, "aggregate_flow.html")
png_path = os.path.join(PLOTS_DIR, "aggregate_flow.png")
fig.write_html(html_path)
fig.write_image(png_path)
print(f"\n✅ Saved aggregate view to: {html_path} and {png_path}")

print("\n✨ All diagrams generated successfully!")

# %%
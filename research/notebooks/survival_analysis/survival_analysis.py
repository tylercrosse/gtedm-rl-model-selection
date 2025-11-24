# %%
"""
Survival Analysis for edX Course Data
======================================

This notebook implements three survival analysis approaches:
1. Kaplan-Meier survival curves (online vs in-person comparison)
2. Cox proportional hazards model (dropout predictors)
3. Milestone progression analysis (gates)
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import clickhouse_connect
from datetime import timedelta
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test
from lifelines.plotting import add_at_risk_counts

# Set up plotting style
plt.style.use("ggplot")
sns.set_palette("husl")

# Configuration
CLICKHOUSE_HOST = os.getenv("CLICKHOUSE_HOST", "localhost")
CLICKHOUSE_PORT = int(os.getenv("CLICKHOUSE_PORT", "8123"))
CLICKHOUSE_USER = os.getenv("CLICKHOUSE_USER", "default")
CLICKHOUSE_PASSWORD = os.getenv("CLICKHOUSE_PASSWORD", "your_secure_password")
EVENTS_TABLE = "edx_analytics.events"

# Output Directory for Plots
# We want to save to research/notebooks/exploration/plots
# This script is in research/notebooks/survival_analysis
PLOTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "exploration", "plots"
)
os.makedirs(PLOTS_DIR, exist_ok=True)
print(f"Saving plots to: {PLOTS_DIR}")

# Parameters
DROPOUT_INACTIVITY_DAYS = 14  # Define dropout as 14+ days of inactivity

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
print("=" * 100)
print("PART 1: DATA PREPARATION FOR SURVIVAL ANALYSIS")
print("=" * 100)

print("\n📊 Fetching student-level engagement data...\n")

# Get student-level activity data
student_activity_df = client.query_df(f"""
SELECT
    course_id,
    user_id,
    MIN(toDate(event_time)) as first_activity_date,
    MAX(toDate(event_time)) as last_activity_date,
    dateDiff('day', MIN(toDate(event_time)), MAX(toDate(event_time))) as active_span_days,
    COUNT(*) as total_events,
    COUNT(DISTINCT toDate(event_time)) as days_active
FROM {EVENTS_TABLE}
WHERE course_id != '' AND user_id != ''
GROUP BY course_id, user_id
HAVING total_events >= 5  -- Filter out noise
""")

student_activity_df["first_activity_date"] = pd.to_datetime(
    student_activity_df["first_activity_date"]
)
student_activity_df["last_activity_date"] = pd.to_datetime(
    student_activity_df["last_activity_date"]
)
student_activity_df["mode"] = student_activity_df["course_id"].apply(determine_mode)

print(
    f"Loaded data for {len(student_activity_df)} students across {student_activity_df['course_id'].nunique()} courses"
)

# Get course-level info
courses_df = client.query_df(f"""
SELECT
    course_id,
    MIN(toDate(event_time)) as course_start_date,
    MAX(toDate(event_time)) as course_end_date,
    dateDiff('day', MIN(toDate(event_time)), MAX(toDate(event_time))) as course_duration_days
FROM {EVENTS_TABLE}
WHERE course_id != ''
GROUP BY course_id
""")
courses_df["course_start_date"] = pd.to_datetime(courses_df["course_start_date"])
courses_df["course_end_date"] = pd.to_datetime(courses_df["course_end_date"])

# Merge course info with student data
student_activity_df = student_activity_df.merge(courses_df, on="course_id", how="left")

# %%
print("\n🎯 Defining Survival Variables...\n")

# Calculate time from course start to student's last activity
student_activity_df["time_to_last_activity"] = (
    student_activity_df["last_activity_date"] - student_activity_df["course_start_date"]
).dt.days

# Define event (dropout) and censoring
# Event = 1 (dropout) if student was inactive before course ended
# Event = 0 (censored) if student was active until course end or near it


def determine_dropout(row):
    """Determine if student dropped out or was censored."""
    days_before_end = (row["course_end_date"] - row["last_activity_date"]).days

    if days_before_end >= DROPOUT_INACTIVITY_DAYS:
        # Student stopped activity well before course ended
        return 1  # Dropped out
    else:
        # Student was active until near the end
        return 0  # Censored


student_activity_df["event"] = student_activity_df.apply(determine_dropout, axis=1)

# Time variable: days from course start to dropout or censoring
student_activity_df["time"] = student_activity_df["time_to_last_activity"]

# Filter out students who started late or have invalid times
student_activity_df = student_activity_df[student_activity_df["time"] >= 0]

print(f"Survival data prepared:")
print(f"  - Total students: {len(student_activity_df)}")
print(
    f"  - Dropout events: {student_activity_df['event'].sum()} ({100 * student_activity_df['event'].mean():.1f}%)"
)
print(
    f"  - Censored: {(~student_activity_df['event'].astype(bool)).sum()} ({100 * (1 - student_activity_df['event'].mean()):.1f}%)"
)

# Calculate engagement features for Cox model later
student_activity_df["events_per_day"] = student_activity_df["total_events"] / (
    student_activity_df["active_span_days"] + 1
)
student_activity_df["log_total_events"] = np.log1p(student_activity_df["total_events"])

# Save prepared data
student_activity_df.to_csv("survival_data.csv", index=False)
print("\n✅ Saved prepared data to survival_data.csv")

# %%
print("\n" + "=" * 100)
print("PART 2: KAPLAN-MEIER SURVIVAL ANALYSIS")
print("=" * 100)

print("\n📈 Fitting Kaplan-Meier survival curves...\n")

# Overall survival
kmf_overall = KaplanMeierFitter()
kmf_overall.fit(
    durations=student_activity_df["time"],
    event_observed=student_activity_df["event"],
    label="Overall",
)

print("Overall Survival Statistics:")
print(f"  Median survival time: {kmf_overall.median_survival_time_:.1f} days")
print(
    f"  Survival at 30 days: {kmf_overall.survival_function_at_times(30).values[0]:.1%}"
)
print(
    f"  Survival at 60 days: {kmf_overall.survival_function_at_times(60).values[0]:.1%}"
)
print(
    f"  Survival at 90 days: {kmf_overall.survival_function_at_times(90).values[0]:.1%}"
)

# %%
print("\n📊 Comparing Online vs In-Person Courses...\n")

# Fit KM for each mode
kmf_online = KaplanMeierFitter()
kmf_in_person = KaplanMeierFitter()

online_data = student_activity_df[student_activity_df["mode"] == "Online"]
in_person_data = student_activity_df[student_activity_df["mode"] == "In-Person"]

kmf_online.fit(
    durations=online_data["time"],
    event_observed=online_data["event"],
    label="Online (MOOC)",
)

kmf_in_person.fit(
    durations=in_person_data["time"],
    event_observed=in_person_data["event"],
    label="In-Person (SPOC)",
)

# Perform log-rank test
results = logrank_test(
    durations_A=online_data["time"],
    durations_B=in_person_data["time"],
    event_observed_A=online_data["event"],
    event_observed_B=in_person_data["event"],
)

print(f"Log-rank test:")
print(f"  Test statistic: {results.test_statistic:.2f}")
print(f"  p-value: {results.p_value:.4f}")
if results.p_value < 0.01:
    print(f"  ✓ Survival curves are significantly different (p < 0.01)")
else:
    print(f"  ✗ No significant difference")

print(f"\nOnline courses:")
print(f"  Median survival: {kmf_online.median_survival_time_:.1f} days")
print(
    f"  Survival at 90 days: {kmf_online.survival_function_at_times(90).values[0]:.1%}"
)

print(f"\nIn-Person courses:")
print(f"  Median survival: {kmf_in_person.median_survival_time_:.1f} days")
print(
    f"  Survival at 90 days: {kmf_in_person.survival_function_at_times(90).values[0]:.1%}"
)

# %%
print("\n📊 Visualization: Survival Curves by Course Mode\n")

fig, ax = plt.subplots(figsize=(12, 7))

kmf_online.plot_survival_function(
    ax=ax, color=MODE_PALETTE["Online"], linewidth=2.5, ci_show=True
)
kmf_in_person.plot_survival_function(
    ax=ax, color=MODE_PALETTE["In-Person"], linewidth=2.5, ci_show=True
)

# Add at-risk counts
add_at_risk_counts(kmf_online, kmf_in_person, ax=ax)

ax.set_xlabel("Days Since Course Start", fontsize=12)
ax.set_ylabel("Survival Probability (Retention)", fontsize=12)
ax.set_title(
    f"Student Retention: Online vs In-Person Courses\n"
    f"Log-rank test: p = {results.p_value:.4f}",
    fontsize=14,
    fontweight="bold",
)
ax.grid(True, alpha=0.3)
ax.set_xlim(0, None)
ax.set_ylim(0, 1.05)

# Add text annotations
ax.text(
    0.98,
    0.02,
    f"Dropout defined as {DROPOUT_INACTIVITY_DAYS}+ days inactivity\n"
    f"n_online = {len(online_data):,}, n_in-person = {len(in_person_data):,}",
    transform=ax.transAxes,
    fontsize=9,
    verticalalignment="bottom",
    horizontalalignment="right",
    bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.3),
)

plt.tight_layout()
plt.savefig(
    os.path.join(PLOTS_DIR, "survival_curves_by_mode.png"), dpi=300, bbox_inches="tight"
)
plt.show()

print("✅ Saved: survival_curves_by_mode.png")

# %%
print("\n📊 Cumulative Hazard Functions\n")

fig, ax = plt.subplots(figsize=(12, 7))

kmf_online.plot_cumulative_density(
    ax=ax, color=MODE_PALETTE["Online"], linewidth=2.5, label="Online"
)
kmf_in_person.plot_cumulative_density(
    ax=ax, color=MODE_PALETTE["In-Person"], linewidth=2.5, label="In-Person"
)

ax.set_xlabel("Days Since Course Start", fontsize=12)
ax.set_ylabel("Cumulative Dropout Probability", fontsize=12)
ax.set_title("Cumulative Dropout Risk by Course Mode", fontsize=14, fontweight="bold")
ax.grid(True, alpha=0.3)
ax.legend()

plt.tight_layout()
plt.savefig(
    os.path.join(PLOTS_DIR, "cumulative_dropout_by_mode.png"),
    dpi=300,
    bbox_inches="tight",
)
plt.show()

print("✅ Saved: cumulative_dropout_by_mode.png")

# %%
print("\n" + "=" * 100)
print("PART 3: COX PROPORTIONAL HAZARDS MODEL")
print("=" * 100)

print("\n🔬 Building Cox Proportional Hazards Model...\n")

# Prepare data for Cox model
# Select relevant features
cox_data = student_activity_df[
    [
        "time",
        "event",
        "mode",
        "total_events",
        "days_active",
        "events_per_day",
        "active_span_days",
    ]
].copy()

# Create binary indicator for mode
cox_data["is_online"] = (cox_data["mode"] == "Online").astype(int)

# Log-transform highly skewed variables
cox_data["log_total_events"] = np.log1p(cox_data["total_events"])
cox_data["log_events_per_day"] = np.log1p(cox_data["events_per_day"])

# Select final features for model
cox_features = cox_data[
    [
        "time",
        "event",
        "is_online",
        "log_total_events",
        "days_active",
        "log_events_per_day",
    ]
].copy()

# Remove any rows with missing values
cox_features = cox_features.dropna()

print(f"Cox model data prepared: {len(cox_features)} students")
print(
    f"Features: {[col for col in cox_features.columns if col not in ['time', 'event']]}"
)

# %%
print("\n📊 Fitting Cox Proportional Hazards Model...\n")

cph = CoxPHFitter()
cph.fit(cox_features, duration_col="time", event_col="event", show_progress=False)

print(cph.summary)

print("\n📊 Hazard Ratios (with 95% CI):")
print("-" * 80)
for coef_name in cph.summary.index:
    hr = cph.summary.loc[coef_name, "exp(coef)"]
    ci_lower = cph.summary.loc[coef_name, "exp(coef) lower 95%"]
    ci_upper = cph.summary.loc[coef_name, "exp(coef) upper 95%"]
    p_value = cph.summary.loc[coef_name, "p"]

    sig = (
        "***"
        if p_value < 0.001
        else "**"
        if p_value < 0.01
        else "*"
        if p_value < 0.05
        else ""
    )

    print(f"{coef_name:25} HR = {hr:.3f} [{ci_lower:.3f}, {ci_upper:.3f}] {sig}")

print("\n" + "-" * 80)
print("Interpretation:")
print("  HR > 1: Increased risk of dropout (harmful)")
print("  HR < 1: Decreased risk of dropout (protective)")
print("  *, **, ***: p < 0.05, 0.01, 0.001")

# %%
print("\n📊 Checking Proportional Hazards Assumption...\n")

# Test proportional hazards assumption
try:
    cph.check_assumptions(cox_features, p_value_threshold=0.05, show_plots=False)
    print("✓ Proportional hazards assumption is satisfied for all covariates")
except Exception as e:
    print(f"⚠️ Some covariates may violate proportional hazards assumption")
    print(f"   Details: {e}")

# %%
print("\n📊 Visualization: Forest Plot (Hazard Ratios)\n")

fig, ax = plt.subplots(figsize=(10, 6))

summary = cph.summary
y_pos = range(len(summary))

# Plot hazard ratios
ax.scatter(summary["exp(coef)"], y_pos, s=100, color="darkblue", zorder=3)

# Plot confidence intervals
for i, idx in enumerate(summary.index):
    ci_lower = summary.loc[idx, "exp(coef) lower 95%"]
    ci_upper = summary.loc[idx, "exp(coef) upper 95%"]
    ax.plot([ci_lower, ci_upper], [i, i], color="darkblue", linewidth=2, zorder=2)

# Reference line at HR = 1
ax.axvline(
    x=1, color="red", linestyle="--", linewidth=2, alpha=0.7, label="No effect (HR=1)"
)

ax.set_yticks(y_pos)
ax.set_yticklabels(summary.index)
ax.set_xlabel("Hazard Ratio (95% CI)", fontsize=12)
ax.set_title(
    "Cox Model: Dropout Risk Factors\n(Forest Plot)", fontsize=14, fontweight="bold"
)
ax.grid(True, alpha=0.3, axis="x")
ax.legend()

# Add text annotations for significant effects
for i, idx in enumerate(summary.index):
    hr = summary.loc[idx, "exp(coef)"]
    p = summary.loc[idx, "p"]
    if p < 0.05:
        if hr > 1:
            ax.text(
                hr,
                i,
                f"  +{(hr - 1) * 100:.0f}%",
                va="center",
                fontsize=9,
                color="darkred",
            )
        else:
            ax.text(
                hr,
                i,
                f"  -{(1 - hr) * 100:.0f}%",
                va="center",
                fontsize=9,
                color="darkgreen",
            )

plt.tight_layout()
plt.savefig(
    os.path.join(PLOTS_DIR, "cox_forest_plot.png"), dpi=300, bbox_inches="tight"
)
plt.show()

print("✅ Saved: cox_forest_plot.png")

# %%
print("\n📊 Predicted Survival Curves by Percentile\n")

# Create example students at 25th, 50th, 75th percentiles
percentiles = [25, 50, 75]
example_students = pd.DataFrame()

for p in percentiles:
    student = pd.DataFrame(
        {
            "is_online": [cox_features["is_online"].median()],
            "log_total_events": [cox_features["log_total_events"].quantile(p / 100)],
            "days_active": [cox_features["days_active"].quantile(p / 100)],
            "log_events_per_day": [
                cox_features["log_events_per_day"].quantile(p / 100)
            ],
        }
    )
    student["percentile"] = p
    example_students = pd.concat([example_students, student], ignore_index=True)

fig, ax = plt.subplots(figsize=(12, 7))

colors = ["green", "orange", "red"]
for i, (_, student) in enumerate(example_students.iterrows()):
    student_data = student.drop("percentile").to_frame().T
    cph.predict_survival_function(student_data).plot(
        ax=ax,
        color=colors[i],
        linewidth=2.5,
        label=f"{int(student['percentile'])}th percentile engagement",
    )

ax.set_xlabel("Days Since Course Start", fontsize=12)
ax.set_ylabel("Survival Probability", fontsize=12)
ax.set_title(
    "Predicted Survival by Engagement Level\n(Cox Model)",
    fontsize=14,
    fontweight="bold",
)
ax.grid(True, alpha=0.3)
ax.legend()
ax.set_ylim(0, 1.05)

plt.tight_layout()
plt.savefig(
    os.path.join(PLOTS_DIR, "cox_predicted_survival.png"), dpi=300, bbox_inches="tight"
)
plt.show()

print("✅ Saved: cox_predicted_survival.png")

# %%
print("\n" + "=" * 100)
print("PART 4: MILESTONE PROGRESSION ANALYSIS")
print("=" * 100)

print("\n🎯 Analyzing progression through course milestones...\n")

# For in-person courses: use exam submission events
# For online courses: use problem completion milestones

# Get exam data for in-person courses
print("Fetching exam events for in-person courses...")

in_person_courses = student_activity_df[student_activity_df["mode"] == "In-Person"][
    "course_id"
].unique()

exam_events_df = client.query_df(f"""
SELECT
    course_id,
    user_id,
    toDate(event_time) as event_date,
    event_type
FROM {EVENTS_TABLE}
WHERE course_id IN ({",".join([f"'{c}'" for c in in_person_courses])})
    AND event_type LIKE '%exam%' 
    AND event_type LIKE '%submitted%'
ORDER BY course_id, user_id, event_date
""")

exam_events_df["event_date"] = pd.to_datetime(exam_events_df["event_date"])
print(f"Found {len(exam_events_df)} exam submission events")

# %%
print("\n📊 Milestone Progression: In-Person Courses\n")

# Merge with course start dates
exam_events_df = exam_events_df.merge(
    courses_df[["course_id", "course_start_date"]], on="course_id"
)

# Calculate days from course start to exam
exam_events_df["days_to_exam"] = (
    exam_events_df["event_date"] - exam_events_df["course_start_date"]
).dt.days

# Number exams for each student
exam_events_df = exam_events_df.sort_values(["course_id", "user_id", "days_to_exam"])
exam_events_df["exam_number"] = (
    exam_events_df.groupby(["course_id", "user_id"]).cumcount() + 1
)

# Get only students with at least one exam
students_with_exams = (
    exam_events_df.groupby(["course_id", "user_id"])
    .size()
    .reset_index(name="num_exams")
)

# Merge with full student list to identify who reached each milestone
in_person_students = student_activity_df[student_activity_df["mode"] == "In-Person"][
    ["course_id", "user_id", "time", "event"]
].copy()

in_person_students = in_person_students.merge(
    students_with_exams, on=["course_id", "user_id"], how="left"
)
in_person_students["num_exams"] = in_person_students["num_exams"].fillna(0)

# Calculate milestone progression funnel
total_students = len(in_person_students)
exam_1 = (in_person_students["num_exams"] >= 1).sum()
exam_2 = (in_person_students["num_exams"] >= 2).sum()
exam_3 = (in_person_students["num_exams"] >= 3).sum()
exam_4 = (in_person_students["num_exams"] >= 4).sum()

print("Milestone Progression Funnel (In-Person Courses):")
print("-" * 80)
print(f"Started course:    {total_students:6,} students (100.0%)")
print(
    f"Reached Exam 1:    {exam_1:6,} students ({100 * exam_1 / total_students:5.1f}%)"
)
print(
    f"Reached Exam 2:    {exam_2:6,} students ({100 * exam_2 / total_students:5.1f}%)"
)
print(
    f"Reached Exam 3:    {exam_3:6,} students ({100 * exam_3 / total_students:5.1f}%)"
)
print(
    f"Reached Exam 4+:   {exam_4:6,} students ({100 * exam_4 / total_students:5.1f}%)"
)

# %%
print("\n📊 Visualization: Milestone Funnel\n")

fig, ax = plt.subplots(figsize=(10, 6))

milestones = ["Start", "Exam 1", "Exam 2", "Exam 3", "Exam 4+"]
counts = [total_students, exam_1, exam_2, exam_3, exam_4]
percentages = [100 * c / total_students for c in counts]

bars = ax.barh(
    milestones, counts, color=MODE_PALETTE["In-Person"], alpha=0.7, edgecolor="black"
)

# Add percentage labels
for i, (count, pct) in enumerate(zip(counts, percentages)):
    ax.text(
        count,
        i,
        f"  {count:,} ({pct:.1f}%)",
        va="center",
        fontsize=11,
        fontweight="bold",
    )

ax.set_xlabel("Number of Students", fontsize=12)
ax.set_title(
    "Milestone Progression Funnel\n(In-Person Courses)", fontsize=14, fontweight="bold"
)
ax.grid(True, alpha=0.3, axis="x")

plt.tight_layout()
plt.savefig(
    os.path.join(PLOTS_DIR, "milestone_funnel_in_person.png"),
    dpi=300,
    bbox_inches="tight",
)
plt.show()

print("✅ Saved: milestone_funnel_in_person.png")

# %%
print("\n📊 Time-to-Milestone Analysis\n")

# For students who reached each exam, analyze time to reach it
for exam_num in range(1, 5):
    students_at_exam = exam_events_df[exam_events_df["exam_number"] == exam_num]

    if len(students_at_exam) > 0:
        median_days = students_at_exam["days_to_exam"].median()
        mean_days = students_at_exam["days_to_exam"].mean()
        std_days = students_at_exam["days_to_exam"].std()

        print(f"Exam {exam_num}:")
        print(f"  Median time to reach: {median_days:.0f} days")
        print(f"  Mean time to reach: {mean_days:.0f} ± {std_days:.0f} days")
        print(f"  Students who reached: {len(students_at_exam):,}")
        print()

# %%
print("\n📊 Visualization: Time-to-Exam Distributions\n")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

for exam_num in range(1, 5):
    ax = axes[exam_num - 1]
    students_at_exam = exam_events_df[exam_events_df["exam_number"] == exam_num]

    if len(students_at_exam) > 0:
        ax.hist(
            students_at_exam["days_to_exam"],
            bins=30,
            color=MODE_PALETTE["In-Person"],
            alpha=0.7,
            edgecolor="black",
        )
        ax.axvline(
            students_at_exam["days_to_exam"].median(),
            color="red",
            linestyle="--",
            linewidth=2,
            label=f"Median = {students_at_exam['days_to_exam'].median():.0f} days",
        )
        ax.set_xlabel("Days from Course Start", fontsize=11)
        ax.set_ylabel("Number of Students", fontsize=11)
        ax.set_title(f"Time to Exam {exam_num}", fontsize=12, fontweight="bold")
        ax.legend()
        ax.grid(True, alpha=0.3, axis="y")

plt.suptitle(
    "Distribution of Time to Each Exam\n(In-Person Courses)",
    fontsize=14,
    fontweight="bold",
)
plt.tight_layout()
plt.savefig(
    os.path.join(PLOTS_DIR, "time_to_exam_distributions.png"),
    dpi=300,
    bbox_inches="tight",
)
plt.show()

print("✅ Saved: time_to_exam_distributions.png")

# %%
print("\n📊 Survival to Each Milestone\n")

# For each exam, create a KM curve for "survival to exam"
fig, ax = plt.subplots(figsize=(12, 7))

colors = plt.cm.viridis(np.linspace(0.2, 0.9, 4))

for exam_num in range(1, 5):
    # Prepare data for this milestone
    milestone_data = in_person_students.copy()
    milestone_data["reached_milestone"] = (
        milestone_data["num_exams"] >= exam_num
    ).astype(int)

    # Get time to milestone for those who reached it
    exam_times = exam_events_df[exam_events_df["exam_number"] == exam_num][
        ["course_id", "user_id", "days_to_exam"]
    ].rename(columns={"days_to_exam": "time_to_milestone"})

    milestone_data = milestone_data.merge(
        exam_times, on=["course_id", "user_id"], how="left"
    )

    # For those who didn't reach it, use their last activity time
    milestone_data["time_to_milestone"] = milestone_data["time_to_milestone"].fillna(
        milestone_data["time"]
    )

    # Fit KM
    kmf = KaplanMeierFitter()
    kmf.fit(
        durations=milestone_data["time_to_milestone"],
        event_observed=milestone_data["reached_milestone"],
        label=f"Exam {exam_num}",
    )

    kmf.plot_survival_function(
        ax=ax, color=colors[exam_num - 1], linewidth=2.5, ci_show=False
    )

ax.set_xlabel("Days Since Course Start", fontsize=12)
ax.set_ylabel("Probability of Reaching Milestone", fontsize=12)
ax.set_title(
    "Milestone Achievement Over Time\n(In-Person Courses)",
    fontsize=14,
    fontweight="bold",
)
ax.grid(True, alpha=0.3)
ax.legend()
ax.set_ylim(0, 1.05)

plt.tight_layout()
plt.savefig(
    os.path.join(PLOTS_DIR, "milestone_achievement_curves.png"),
    dpi=300,
    bbox_inches="tight",
)
plt.show()

print("✅ Saved: milestone_achievement_curves.png")

# %%
print("\n" + "=" * 100)
print("SUMMARY AND CONCLUSIONS")
print("=" * 100)

print(f"""
✅ ANALYSIS COMPLETE!

Generated Files:
1. survival_data.csv - Prepared survival analysis dataset
2. survival_curves_by_mode.png - KM curves comparing online vs in-person
3. cumulative_dropout_by_mode.png - Cumulative dropout risk
4. cox_forest_plot.png - Hazard ratios for dropout predictors
5. cox_predicted_survival.png - Predicted survival by engagement level
6. milestone_funnel_in_person.png - Progression through exams
7. time_to_exam_distributions.png - Time to reach each exam
8. milestone_achievement_curves.png - KM curves for milestone achievement

Key Findings:

1. KAPLAN-MEIER ANALYSIS:
   - Overall median survival: {kmf_overall.median_survival_time_:.0f} days
   - Online median survival: {kmf_online.median_survival_time_:.0f} days
   - In-person median survival: {kmf_in_person.median_survival_time_:.0f} days
   - Log-rank test p-value: {results.p_value:.4f}

2. COX MODEL:
   {cph.summary.to_string()}

3. MILESTONE PROGRESSION (In-Person):
   - {100 * exam_1 / total_students:.1f}% reach Exam 1
   - {100 * exam_2 / total_students:.1f}% reach Exam 2
   - {100 * exam_3 / total_students:.1f}% reach Exam 3
   - {100 * exam_4 / total_students:.1f}% reach Exam 4+

""")

print("=" * 100)

# Temporal Modeling Discussion: Beyond Fixed 14-Day Windows

**Date:** December 1, 2025
**Context:** Discussion of sampling strategy limitations and opportunities for richer temporal modeling

## Current Approach: Fixed 14-Day Window

### Implementation
- **Observation window:** First 14 days after student's initial activity
- **Prediction window:** Next 14 days (dropout = no activity)
- **Sampling:** Random selection from qualifying pairs (≥10 events, ≥3 active days, ≥28 day span)

### Advantages
1. **Early intervention**: Predicts dropout very early (after just 14 days)
2. **Uniformity**: All samples have same temporal structure
3. **Course-agnostic**: Works across courses without metadata
4. **Simplicity**: Clean experimental design, easy to interpret
5. **Rolling enrollment**: Works for MOOCs with continuous enrollment

### Limitations
- **Temporally agnostic**: Treats all 14-day windows as equivalent
- **Ignores course structure**: Doesn't account for milestones, assessments, or natural decision points
- **Misses progression dynamics**: Student behavior changes as they progress through course
- **Uniform across modalities**: Treats online MOOC (14-day average engagement) and in-person (45-day average) identically

## Exploratory Analysis Findings

From `research/notebooks/exploration/`:

1. **Sawtooth patterns** (`sawtooth_analysis.ipynb`):
   - Periodic engagement spikes around deadlines
   - Suggests dropout risk varies by proximity to assessments

2. **Course transitions** (`sankey_flow_analysis.ipynb`):
   - Students drop between courses differently than mid-course
   - Re-enrollment dropout is a different phenomenon

3. **Modality differences** (`course_data_analysis.ipynb`):
   - In-person: 5,942 events/pair, 45.4 active days
   - Online MOOC: 1,197 events/pair, 14.0 active days
   - **5× engagement gap** suggests different dropout timescales

4. **Relative time dynamics** (various notebooks):
   - Early dropout vs. late dropout are behaviorally distinct
   - "First week curse" vs. "midterm slump" vs. "final stretch burnout"

## Alternative Temporal Modeling Approaches

### Option 1: Milestone-Aware Sampling
**Concept:** Sample observation windows relative to course progression milestones (25%, 50%, 75% completion)

```python
# Instead of: "14 days from first activity"
# Do: "14 days before 25% completion", "14 days before 50% completion"

def sample_milestone_relative(user_id, course_id):
    milestones = get_course_milestones(course_id)  # e.g., first exam, midterm
    samples = []

    for milestone in milestones:
        if student_reached_milestone(user_id, milestone):
            obs_end = milestone.date - timedelta(days=0)
            obs_start = obs_end - timedelta(days=14)
            samples.append(create_sample(obs_start, obs_end))

    return samples
```

**Pros:**
- Captures dropout patterns around natural decision points
- More pedagogically meaningful (students quit after assessments)
- Better alignment with "what educators care about"

**Cons:**
- Requires course structure metadata (may not be available)
- Can't predict early dropout (before first milestone)
- Less comparable across courses with different structures
- Harder to generalize to new courses

**Feasibility:** Low (requires metadata we likely don't have)

---

### Option 2: Calendar-Relative Windows
**Concept:** Sample relative to course official start date (works for in-person sections)

```python
# "Observation window: weeks 2-3 from course start"
# "Prediction: dropout by week 5"

def sample_calendar_relative(user_id, course_id):
    course_start = get_course_start_date(course_id)

    # Sample at different course weeks
    samples = []
    for week in [2, 4, 6, 8]:  # weeks 2, 4, 6, 8
        obs_start = course_start + timedelta(weeks=week-1)
        obs_end = course_start + timedelta(weeks=week)
        pred_end = course_start + timedelta(weeks=week+2)

        if student_active_during(user_id, obs_start, obs_end):
            samples.append(create_sample(obs_start, obs_end, pred_end))

    return samples
```

**Pros:**
- Aligns with **in-person semester structure** (5× engagement population)
- Captures "first exam" dropout, "midterm crisis" dropout
- Handles sawtooth patterns (periodic engagement around deadlines)
- More meaningful for degree-seeking students

**Cons:**
- Requires course start dates
- Doesn't work for MOOCs with rolling enrollment
- Treats late enrollees oddly (start in week 3, but window is "week 2-3")

**Feasibility:** Medium (course start dates may be extractable from course_id)

---

### Option 3: Modality-Adaptive Windows
**Concept:** Different sampling strategies for online vs. in-person based on behavioral timescales

```python
def sample_modality_adaptive(user_id, course_id, modality):
    if modality == "in-person":
        # Longer windows for sustained engagement
        obs_days = 28  # 4 weeks
        pred_days = 14  # 2 weeks
    else:  # online MOOC
        # Shorter windows for faster churn
        obs_days = 7   # 1 week
        pred_days = 7  # 1 week

    return create_sample(
        start=first_activity,
        obs_days=obs_days,
        pred_days=pred_days
    )
```

**Pros:**
- Tailored to behavioral differences (5× engagement gap)
- Respects different dropout timescales
- Could improve prediction for each subpopulation

**Cons:**
- Less comparable across modalities
- More complex experimental design
- Meta-learner might already handle this via modality feature

**Feasibility:** High (we already have modality labels)

---

### Option 4: Multi-Window Ensemble (RECOMMENDED)
**Concept:** Generate multiple samples per student at different temporal contexts

```python
def sample_multi_window(user_id, course_id, modality):
    """
    Generate multiple samples per student at different temporal stages.
    Each sample represents a different dropout risk context.
    """
    samples = []

    # Sample 1: Early engagement (universal, days 1-14)
    samples.append({
        'context': 'early',
        'obs_window': (0, 14),
        'pred_window': (14, 28),
        'description': 'First-week engagement, predicting second-week dropout'
    })

    # Sample 2: Sustained engagement (if they make it, days 15-28)
    if student_active_span >= 28:
        samples.append({
            'context': 'sustained',
            'obs_window': (14, 28),
            'pred_window': (28, 42),
            'description': 'Week 2-3 engagement, predicting week 4-5 dropout'
        })

    # Sample 3: Mid-course (if they make it, days 30-44)
    if student_active_span >= 44:
        samples.append({
            'context': 'mid',
            'obs_window': (30, 44),
            'pred_window': (44, 58),
            'description': 'Mid-course persistence'
        })

    # Modality-specific samples
    if modality == "in-person" and has_course_start_date(course_id):
        # Calendar-relative for in-person
        course_start = get_course_start_date(course_id)
        samples.append({
            'context': 'calendar_week_2_4',
            'obs_window': calendar_weeks(course_start, 2, 4),
            'pred_window': calendar_weeks(course_start, 5, 7),
            'description': 'Pre-midterm engagement'
        })

    return samples
```

**Pros:**
- Captures different dropout patterns (early vs. late)
- Richer dataset (3-4× samples from same students)
- Can train specialized models for each temporal context
- **Perfect for meta-learning**: "Which model for which temporal stage?"
- Addresses progression dynamics question
- Enables "dropout trajectory" modeling

**Cons:**
- Data leakage concerns (same student appears multiple times)
- Need careful train/test splitting (split by **student**, not sample)
- More complex analysis
- Longer data collection time

**Feasibility:** High (straightforward extension of current approach)

**Train/Test Split Strategy:**
```python
# CRITICAL: Split by student_id, not by sample
unique_students = df['user_id'].unique()
train_students, test_students = train_test_split(
    unique_students,
    test_size=0.2,
    random_state=42
)

train_samples = df[df['user_id'].isin(train_students)]
test_samples = df[df['user_id'].isin(test_students)]
```

---

## Recommendation for Current Paper

**Keep the current 14-day fixed window approach** because:

1. ✅ **Simplicity for reviewers**: Easy to understand and replicate
2. ✅ **Early intervention value**: Practitioners care about early prediction
3. ✅ **Already implemented**: You have results, working code, cached samples
4. ✅ **Fair comparison**: Meta-learner results are meaningful
5. ✅ **Publication timeline**: Don't introduce major changes this late

**Add a "Future Work" section** discussing:
- Milestone-aware sampling for richer temporal modeling
- Modality-adaptive windows to respect behavioral differences
- Multi-window approach for meta-learning across temporal contexts
- "When" question: Does optimal model vary by course stage?

---

## Recommendation for Dissertation/Extended Work

**Implement the Multi-Window Ensemble approach:**

### Phase 1: Multi-Window Data Collection
```python
# research/models/engagement_prediction/dropout_prediction_multiwindow.py

def build_multiwindow_dataset(client, sample_size, modality_aware=True):
    """
    Build dataset with multiple temporal contexts per student.
    """
    students = sample_students(sample_size)
    samples = []

    for student in students:
        windows = generate_windows(student, modality_aware)
        samples.extend(windows)

    # CRITICAL: Track student_id for proper splitting
    return samples  # Each sample has: features, label, student_id, window_context
```

### Phase 2: Context-Aware Meta-Learning
```python
# Add temporal context to meta-learner state
state = {
    'features': engagement_features,        # 28-dim
    'probabilities': model_probabilities,   # 5-dim
    'modality': modality_flag,              # 1-dim
    'temporal_context': [                   # 4-dim (one-hot)
        'early',      # days 1-14
        'sustained',  # days 15-28
        'mid',        # days 30-44
        'calendar'    # calendar-relative (in-person only)
    ],
    'dropout_risk_bin': risk_bin            # 3-dim (one-hot)
}

# Meta-learner can learn: "Use GB for early+low-risk, LR for mid+high-risk"
```

### Phase 3: Analysis Questions
1. **Does optimal model vary by temporal context?**
   - "Is GB better for early dropout, LR for late dropout?"

2. **Do dropout predictors differ across course stages?**
   - Feature importance analysis per temporal window

3. **Can we build dropout trajectory models?**
   - Predict "will they dropout by week 2, 4, 6, or 8?"

4. **Does meta-learner outperform fixed models across all contexts?**
   - Sliced evaluation by temporal window

---

## Implementation Timeline (Post-Paper)

### Short-term (1-2 weeks)
- [ ] Implement multi-window sampling in `dropout_prediction_multiwindow.py`
- [ ] Collect dataset with 3-4 windows per student (target: 30k total samples from 10k students)
- [ ] Update meta-learner to include temporal context in state
- [ ] Run baseline comparison (fixed model vs. meta-learner per window)

### Medium-term (1 month)
- [ ] Analyze feature importance across temporal contexts
- [ ] Build context-specific models (early vs. sustained vs. mid)
- [ ] Implement "dropout trajectory" prediction (multi-class: week 2/4/6/8/never)
- [ ] Sliced evaluation by temporal window + modality

### Long-term (2-3 months)
- [ ] Milestone-aware sampling (if metadata becomes available)
- [ ] Calendar-relative analysis for in-person cohorts
- [ ] Survival analysis integration (time-to-dropout prediction)
- [ ] Full dissertation chapter on temporal dynamics

---

## Related Research Questions

### RQ4: Temporal Specialization
**"Does optimal model selection depend on where the student is in their learning trajectory?"**

**Hypothesis:** Early dropout (days 1-14) is driven by different factors than late dropout (days 30+):
- Early: Initial engagement, difficulty shock, course expectations
- Late: Sustained motivation, life circumstances, accumulated frustration

**Test:** Compare oracle action distributions across temporal contexts.

### RQ5: Trajectory Modeling
**"Can we predict not just 'will they drop out' but 'when will they drop out'?"**

**Approach:** Multi-class classification or survival analysis:
- Predict dropout timing: week 2 / week 4 / week 6 / week 8+ / never
- Enables graduated interventions (urgent vs. watchful waiting)

### RQ6: Modality-Temporal Interaction
**"Do online MOOC students and in-person students have different dropout trajectories?"**

**Hypothesis:**
- Online MOOC: Rapid early dropout (week 1-2), then stabilizes
- In-person: Periodic dropout around exams (weeks 4, 8, 12)

**Test:** Survival curves stratified by modality + temporal context.

---

## Key Insights for Paper Discussion

1. **Current approach is principled**: 14-day fixed window is not "wrong"—it's a valid early-intervention design optimized for simplicity and generalizability.

2. **Exploratory analysis revealed untapped structure**: Your notebooks show rich temporal patterns (sawtooth, milestones, modality differences) that current approach doesn't exploit.

3. **Meta-learning motivation strengthened**: If dropout patterns differ by temporal context, meta-learning becomes even more valuable ("which model for which stage?").

4. **Future work is clear**: Multi-window ensemble is a natural extension that preserves current work while enabling richer temporal modeling.

5. **Practical value**: Educators care about "when will they drop?" not just "will they drop?"—temporal modeling addresses this directly.

---

## References to Codebase

- **Current implementation:** `research/models/engagement_prediction/dropout_prediction.py`
- **Exploratory analysis:** `research/notebooks/exploration/`
  - `sawtooth_analysis.ipynb` - Periodic engagement patterns
  - `sankey_flow_analysis.ipynb` - Course-to-course transitions
  - `course_data_analysis.ipynb` - Modality differences (5× gap)
  - `spike_timing_analysis.ipynb` - Temporal event clustering
- **Dataset statistics:** `results/dropout_samples_obs14_pred14_10000.npz`
- **Research log:** Entry #16 discusses sliced evaluation by dropout risk

---

## Action Items

### For Current Paper Submission
- [x] Add cross-modality context to Data and Features section
- [ ] Add 1-2 sentences in Future Work about temporal modeling extensions
- [ ] Mention in Discussion that modality differences motivate adaptive windows

### For Dissertation Extension
- [ ] Create `dropout_prediction_multiwindow.py`
- [ ] Design temporal context features (early/sustained/mid/calendar)
- [ ] Implement student-based train/test splitting
- [ ] Run pilot experiment with 3-window sampling on 1k students

---

**Conclusion:** The fixed 14-day window approach is solid for the current paper. The multi-window ensemble approach is the natural next step for your dissertation, enabling you to answer "when does which model work?" questions that are central to your meta-learning research.

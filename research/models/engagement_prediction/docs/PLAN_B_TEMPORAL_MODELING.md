# Plan B: Temporal Modeling for Meta-Learning State Enrichment

**Created:** December 3, 2025
**Status:** PRESERVED FOR FUTURE WORK
**Context:** This document captures the rationale and roadmap for temporal modeling extensions, motivated by the diagnostic cascade findings in the current paper.

---

## Why Temporal Modeling? (Empirical Motivation)

The diagnostic cascade analysis (Section 6 of the paper) established that **state representation inadequacy** is the root cause of meta-learning failure. Three key findings motivate temporal modeling:

### Finding 1: 39.1% k-NN Consistency Ceiling
- Similar states in the training buffer agree on oracle actions only 39.1% of the time
- This means even perfect memorization would generalize correctly only 39% of the time
- **Implication:** Current features lack information the oracle uses to make decisions

### Finding 2: Features Provide ZERO Value
- Probs-only (5-dim) achieves identical performance to full state (31-dim)
- 22-23 engineered behavioral features are completely redundant with model probabilities
- **Implication:** We need features *orthogonal* to probabilities, not more behavioral features

### Finding 3: Universal LR Avoidance (Distribution Shift)
- Training buffer: GB 34%, LR 22%, RF 19% (diverse)
- Test oracle: LR 91.5% (heavily skewed)
- **Implication:** The training/test mismatch may be caused by different *temporal contexts* in train vs. test

---

## The Temporal Context Hypothesis

**Core Hypothesis:** The oracle's model selection strategy varies by *when* in the course a sample occurs, not just *what* the student did. Temporal context provides the orthogonal signal dimension that current features lack.

### Why This Might Work

1. **Different dropout mechanisms at different stages:**
   - Early dropout (days 1-14): Difficulty shock, expectation mismatch, course quality
   - Sustained dropout (days 15-28): Motivation fade, life circumstances, falling behind
   - Mid-course dropout (days 30+): Accumulated frustration, exam failure, burnout

2. **Different models may excel at different stages:**
   - GB: May detect sudden "difficulty shock" patterns (early dropout)
   - LR: May capture gradual "motivation decay" trends (sustained dropout)
   - RF: May handle complex interactions in mid-course behavior

3. **Explains train/test distribution shift:**
   - If training buffer has more "early context" samples and test has more "sustained context"
   - Oracle actions would differ systematically → explaining the 91.5% LR preference in test

### Concrete Prediction

If temporal context is the missing signal:
- Adding course-stage features (early/sustained/mid) to state representation
- Should increase k-NN consistency from 39.1% toward 60%+
- Which is the threshold for viable offline learning

---

## Implementation Roadmap

### Phase 1: Multi-Window Data Collection (1-2 weeks)

**Goal:** Generate multiple samples per student at different temporal stages.

```python
# research/models/engagement_prediction/dropout_prediction_multiwindow.py

def sample_multi_window(user_id, course_id):
    """Generate samples at different temporal stages for same student."""
    samples = []

    # Sample 1: Early (days 1-14 → predict 14-28)
    samples.append({
        'context': 'early',
        'obs_window': (0, 14),
        'pred_window': (14, 28),
    })

    # Sample 2: Sustained (days 15-28 → predict 28-42)
    if active_span >= 28:
        samples.append({
            'context': 'sustained',
            'obs_window': (14, 28),
            'pred_window': (28, 42),
        })

    # Sample 3: Mid-course (days 30-44 → predict 44-58)
    if active_span >= 44:
        samples.append({
            'context': 'mid',
            'obs_window': (30, 44),
            'pred_window': (44, 58),
        })

    return samples

# CRITICAL: Split by student_id, not by sample
train_students, test_students = train_test_split(unique_students, test_size=0.2)
```

**Expected Output:**
- 30k samples from 10k students (3 windows each on average)
- Each sample tagged with temporal context (early/sustained/mid)
- Student-based train/test split to avoid leakage

### Phase 2: State Enrichment with Temporal Context (1 week)

**Goal:** Add temporal context to meta-learner state representation.

```python
# Updated state construction in dqn_meta_v2.py

state = {
    'features': engagement_features,        # 28-dim (or 5-dim probs-only)
    'probabilities': model_probabilities,   # 5-dim
    'modality': modality_flag,              # 1-dim
    'dropout_risk_bin': risk_bin,           # 3-dim (one-hot)
    'temporal_context': context_onehot,     # 3-dim (early/sustained/mid)
}
# Total: 40-dim state (or 17-dim for probs-only + context)
```

**Key Test:** Run k-NN consistency analysis on enriched states
- Target: >60% neighbor agreement (up from 39.1%)
- If achieved, offline meta-learning becomes feasible

### Phase 3: Context-Conditional Meta-Learning (2 weeks)

**Goal:** Train and evaluate meta-policies that leverage temporal context.

```python
# Hypothesis testing: Does oracle prefer different models at different stages?

# Analysis 1: Oracle action distribution by context
oracle_actions_early = buffer[buffer['context'] == 'early']['oracle_action']
oracle_actions_sustained = buffer[buffer['context'] == 'sustained']['oracle_action']
oracle_actions_mid = buffer[buffer['context'] == 'mid']['oracle_action']

# Prediction: GB dominates early, LR dominates sustained, RF dominates mid

# Analysis 2: Per-context baseline performance
for context in ['early', 'sustained', 'mid']:
    context_test = test[test['context'] == context]
    for model in ['lr', 'rf', 'gb', 'calib_rf', 'stacking']:
        print(f"{context} + {model}: {accuracy(context_test, model)}")
```

**Success Metrics:**
1. k-NN consistency >60%
2. Oracle shows context-dependent action preferences
3. Meta-learner beats context-specific best baseline
4. DQN oracle agreement >40% (up from 8.5%)

---

## Key Files and Resources

### Existing Implementation
- `dropout_prediction.py`: Current fixed-window implementation
- `dqn_meta_v2.py`: DQN with state augmentation (risk bins)
- `analyze_buffer_quality.py`: k-NN consistency analysis

### Documentation
- `temporal_modeling_discussion.md`: Full discussion of approaches (THIS DIRECTORY)
- `RESULTS_SUMMARY.md`: Current experiment results
- `research_log.md`: Entries #17-18 discuss temporal extensions

### Exploratory Analysis
- `sawtooth_analysis.ipynb`: Periodic engagement patterns
- `course_data_analysis.ipynb`: Modality differences (5x engagement gap)
- `spike_timing_analysis.ipynb`: Event timing clusters

### Paper References
- Section 6: "Analysis of Meta-Learning Learnability"
- Section 7.4: "Temporal Modeling Extensions"
- Appendix C: Full buffer quality analysis

---

## Decision Gates

Before investing significant time, verify these assumptions:

### Gate 1: Oracle Varies by Context (1-2 days)
```bash
# Quick analysis: Do oracle actions differ by temporal context?
# If oracle always picks LR regardless of context → temporal context won't help
uv run python -c "
from dropout_prediction import load_samples
samples = load_samples('results/dropout_samples_obs14_pred14_10000.npz')
# Proxy: Compare oracle actions for early vs late first-activity dates
"
```

### Gate 2: k-NN Improves with Context (3-5 days)
```bash
# Add context to states, rerun k-NN analysis
# If consistency stays at ~40% → temporal context is not the missing signal
uv run python analyze_buffer_quality.py --add-temporal-context
```

### Gate 3: Baseline Performance Varies (3-5 days)
```bash
# If all models perform equally across contexts → context doesn't matter
uv run python sliced_evaluation.py --slice-by temporal_context
```

---

## Alternative Approaches (If Temporal Context Fails)

If temporal context doesn't raise k-NN consistency above 60%:

### Option A: Model Disagreement Features
```python
# Features capturing when models disagree
state['prob_std'] = np.std(probabilities)
state['prob_max_min'] = np.max(probabilities) - np.min(probabilities)
state['pairwise_diffs'] = compute_pairwise_diffs(probabilities)  # 10-dim
```

### Option B: Prediction Entropy
```python
# Confidence/uncertainty indicators
state['entropy'] = -np.sum(probs * np.log(probs + 1e-10))
state['margin'] = np.sort(probs)[-1] - np.sort(probs)[-2]  # top-2 gap
```

### Option C: Online Exploration
- Abandon offline RL entirely
- Deploy epsilon-greedy policy that explores
- Collect new buffer with online feedback
- Much more complex but avoids distributional shift

---

## Summary

**The Problem:** Meta-learning fails because current features (39.1% k-NN consistency) are insufficient to predict oracle actions.

**The Hypothesis:** Temporal context (when in course) provides orthogonal signal that explains oracle's model selection strategy.

**The Test:** Add course-stage features, verify k-NN consistency rises above 60%.

**The Payoff:** If successful, enables offline meta-learning with >40% oracle agreement (vs. current 8.5%).

**Time Investment:** 4-6 weeks for full implementation and evaluation.

**Pickup Point:** Start with Gate 1 (oracle varies by context analysis) - if this fails, temporal context is not the answer.

---

## Quick Start Commands

```bash
# 1. Read the full temporal modeling discussion
cat research/models/engagement_prediction/docs/temporal_modeling_discussion.md

# 2. Review current buffer quality analysis
uv run python research/models/engagement_prediction/analyze_buffer_quality.py

# 3. Check existing sliced evaluation
uv run python research/models/engagement_prediction/sliced_evaluation.py

# 4. Review paper section on temporal extensions
grep -A 50 "Temporal Modeling Extensions" report/main.tex
```

---

*This document is designed to make resuming Plan B as frictionless as possible. All context, rationale, and implementation details are captured here.*

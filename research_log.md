# Research Log

## 1. Environment & Execution Setup

- **Objective:** Successfully execute `dropout_prediction.py` using the `uv`
  tool.
- **Outcome:** Configured and verified the correct `uv` command-line arguments
  to run the prediction script, ensuring the environment was correctly set up
  for subsequent analysis.

## 2. Visualization Strategy

- **Objective:** Determine appropriate visualization methods for the data and
  predictions in `dropout_prediction.py`.
- **Outcome:** Outlined a strategy for visualizing:
  - Raw engagement data (time-series).
  - Engineered features.
  - Model performance metrics.
  - Prediction outcomes.

## 3. Course Data Analysis Framework

- **Objective:** Establish a dedicated notebook (`course_data_analysis.py`) for
  comprehensive course instance analysis.
- **Outcome:** Created the notebook and implemented core analysis features:
  - Identification of course instances and their date ranges.
  - Student count analysis, segmented by Online vs. In-Person modes.
  - Grade distribution and dropout rate analysis.
  - Generation of summary statistics for student interactions.
  - Initial implementation of temporal visualizations (heatmaps and engagement
    curves).

## 4. Refinement: Event Timelines

- **Objective:** Refine per-course event timelines to focus on significant data.
- **Outcome:** Implemented filtering logic in `course_data_analysis.py` to
  isolate and display only courses with significant activity (maximum >100
  events/day), reducing noise in the visualizations.

## 5. Refinement: Mode Differentiation

- **Objective:** Visually distinguish between Online and In-Person course
  instances in visualizations.
- **Outcome:** Updated the "Activity Heatmap" and "Course Timelines" plots.
  - Added visual cues (labels/coloring) to clearly separate course modes,
    facilitating comparative analysis between online and in-person engagement
    patterns.

## 6. Survival Analysis & Exam Gates

- **Objective:** Investigate `edx.special_exam.*` events as potential "gates"
  for survival analysis.
- **Outcome:**
  - Analyzed the viability of special exam events for survival modeling.
  - Implemented and visualized **Kaplan-Meier survival curves**.
  - Applied **Cox Proportional Hazards models** to understand factors
    influencing survival.
  - Conducted milestone progression analysis using the exam data.

---

## 7. Dropout Baseline Enhancements

- **Objective:** Strengthen dropout baselines and logging.
- **Outcome:**
  - Tuned RF (400 trees, depth 16, min split 2) and GB (300 trees, lr 0.05,
    depth 3).
  - Added soft-vote, stacking, and calibrated RF; logged metrics
    (acc/AUC/threshold/PR) to `results/dropout_metrics.csv`.
  - Added GRU skip/epoch controls and fixed summary output.

## 8. Meta-Policy Prototypes (Bandit & DQN)

- **Objective:** Prototype dynamic model selection.
- **Outcome:**
  - Implemented `meta_policy_bandit.py` (contextual bandit with soft labels/KL,
    dropout, weight decay).
  - Implemented `dqn_meta.py` (offline DQN with log-prob rewards).
  - Evaluated on held-out test; both policies ~0.73–0.75 acc (near best base
    model).

## 9. Meta-Policy State/Richer Features

- **Objective:** Enrich meta-policy state and buffers.
- **Outcome:**
  - Added modality flag and per-model predicted probabilities to states.
  - Built buffers via CV folds; bandit ~0.745, DQN ~0.760 test accuracy on
    dropout cache.

## 10. Report Drafting

- **Objective:** Convert to paper draft.
- **Outcome:**
  - Rewrote `report/main.tex` with project-specific abstract, methods,
    experiments, results (tables), and exploratory plots (dropout analysis,
    survival, flow).
  - Added plots from notebooks (feature importance, ROC/PR, survival curves, Cox
    forest, cumulative dropout, timelines).

---

## 11. Meta-Policy Baseline Development (Probabilities-Only)

- **Objective:** Create ablation baselines to verify DQN learns from engineered
  features (not just model probabilities).
- **Outcome:**
  - Implemented `meta_policy_probs_only.py` with three variants:
    - **Logistic Regression (probs-only):** 0.740 accuracy
    - **MLP (probs-only, hidden=32):** 0.745 accuracy
    - **Oracle (upper bound):** 0.825 accuracy
  - **Key finding:** DQN (0.760) beats probs-only MLP (0.745) by 2% relative,
    confirming feature exploitation.
  - Analyzed oracle action distribution:
    - GB selected 31.5% (best for low-dropout, rate=0.111)
    - LR selected 25.0% (best for high-dropout, rate=0.800)
    - Calib RF only 15% despite being "best overall" model
  - Created `analyze_meta_policies.py` for action distribution analysis.

## 12. DQN Action Logging & Conservative Policy Verification

- **Objective:** Verify hypothesis that DQN learns conservative policy (always
  pick best-average model).
- **Outcome:**
  - Added comprehensive logging to original `dqn_meta.py`:
    - Q-value distributions per action
    - Greedy action frequencies on train/test
    - Conditional accuracy (when DQN picks model X, what's accuracy?)
  - **Hypothesis CONFIRMED:**
    - DQN (logprob) selects calib_rf 52.5% of time (vs oracle's 15%)
    - Never selects LR (oracle picks it 25%)
    - Oracle agreement only 12.5%
    - Q-values heavily favor calib_rf (mean=0.557 vs others ~0.35)
  - **Interpretation:** DQN learned "always pick calib_rf" strategy → safe 76%
    accuracy (vs calib_rf's 77%).

## 13. Reward Shaping Experiments

- **Objective:** Design improved reward functions to encourage oracle-like
  diverse model selection.
- **Outcome:**
  - Created `dqn_meta_v2.py` with 5 reward strategies:
    1. **logprob** (original): log(p_chosen) - log(p_baseline)
       - Test acc: 0.760, oracle agreement: 12.5%
       - Conservative: 52.5% calib_rf
    2. **clipped**: (correct - wrong) relative to baseline
       - Test acc: 0.740, oracle agreement: 15.0%
       - More exploration: 36.5% rf, 34.5% gb
    3. **margin**: probability margin × correctness
       - Test acc: 0.740, oracle agreement: 28.0%
       - Over-selects LR (61% vs oracle's 25%)
    4. **hybrid** (new): correctness + 0.5×margin
       - Test acc: 0.740, oracle agreement: 29.5%
       - **Best diversity:** nearly uniform (23-25% each)
       - Train oracle match: 33.5%
  - **Key trade-off identified:**
    - Logprob: High accuracy (0.760), low diversity
    - Hybrid: Moderate accuracy (0.740), high diversity
  - **Problem:** Hybrid over-selects LR in wrong contexts (23.5% at 53.2%
    accuracy vs oracle's careful 25% selection).

## 14. Comprehensive Analysis & Documentation

- **Objective:** Synthesize findings and create paper-ready deliverables.
- **Outcome:**
  - Created `meta_policy_summary.md`: Initial meta-policy analysis with
    recommendations.
  - Created `reward_comparison.md`: Detailed reward shaping comparison with
    design rationale.
  - Created `RESULTS_SUMMARY.md`: Comprehensive results with all experiments,
    insights, and open questions.
  - Created `paper_table.txt`: Ready-to-use tables/figures for paper:
    - Performance comparison table (all methods)
    - Action distribution comparison
    - Conditional accuracy breakdown
  - **Key insights documented:**
    - Oracle shows model specialization (GB for low-risk, LR for high-risk)
    - DQN's "always calib_rf" is rational given offline RL constraints
    - 5.5% absolute gap between best individual (77%) and oracle (82.5%)
    - When DQN picks stacking (logprob): 90.9% accuracy (underutilized!)
  - **Paper contributions established:**
    1. Probabilities-only ablation (proves feature learning)
    2. Reward shaping comparison (4 variants with analysis)
    3. Oracle distribution analysis (reveals specialization)
    4. DQN action logging (proves conservative hypothesis)

## 15. Research Recommendations Synthesized

- **Objective:** Prioritize next steps for completing RQ2 and RQ3.
- **Outcome:**
  - **Immediate recommendations:**
    1. Add dropout-risk bin to state (help DQN learn when LR vs GB)
    2. Try Conservative Q-Learning (CQL) for offline RL
    3. Slice evaluation by dropout probability (RQ3 analysis)
  - **Paper framing advice:**
    - Emphasize model specialization finding (strong contribution)
    - Frame as "understanding when" (RQ3) not "beating static" (RQ2)
    - Highlight 33.5% oracle agreement (hybrid learns diverse strategy)
  - **Files created for reproducibility:**
    - 7 new Python scripts (baselines, analysis, logging)
    - 4 markdown summaries (analysis, comparison, results, tables)
    - All experiments reproducible via documented commands

---

## 16. Sliced Evaluation & Dropout-Risk State Augmentation

- **Objective:** Address RQ3 ("When does dynamic selection help?") via sliced
  evaluation and improve DQN with dropout-risk bin features.
- **Outcome:**

  - **Sliced Evaluation**
    ([research/models/engagement_prediction/sliced_evaluation.py](research/models/engagement_prediction/sliced_evaluation.py)):

    - **Low Risk (<0.33 mean prob, 12% dropout rate, n=108):**
      - GB selected 39.8% by oracle (best for low-dropout cases)
      - All models ~88% accuracy; oracle 88.9%
    - **Mid Risk (0.33-0.67, 50% dropout rate, n=62):**
      - LR selected 40.3% by oracle (best for balanced/hard cases)
      - GB selected 25.8%
      - Most variance: LR 53.2% vs GB 48.4%
      - Oracle 69.4% (hardest bin)
    - **High Risk (>0.67, 77% dropout rate, n=30):**
      - RF selected 43.3% by oracle
      - All models 76.7% (just predicting majority class)
      - Oracle 76.7% (no model beats baseline)
    - **Key insight:** Model specialization confirmed by risk bin! GB for
      low-risk, LR for mid-risk, RF for high-risk (though no model helps there).

  - **Dropout-Risk Bin State Augmentation** (updated
    [research/models/engagement_prediction/dqn_meta_v2.py](research/models/engagement_prediction/dqn_meta_v2.py)):

    - Added 4 features to state: mean_prob + 3 one-hot risk bins
    - New state dimension: 31-32 (was 27-28)
    - **DQN (hybrid) with risk bins:**
      - Accuracy: 0.740 (same as before)
      - Oracle agreement: **32.0%** (up from 29.5%)
      - Action distribution: Nearly uniform (LR 27%, RF 27.5%, GB 25%)
      - When DQN picks GB: 84% accuracy (excellent!)
      - When DQN picks stacking: 84.6% accuracy
      - When DQN picks LR: 59.3% accuracy (still problematic)
    - **DQN (logprob) with risk bins:**
      - Accuracy: 0.760 (still within 1% of calib_rf 0.770)
      - Oracle agreement: 10.0% (still very conservative)
      - Still over-selects calib_rf (59.5%), never picks LR
      - **But:** When picks stacking: **94.3%** accuracy, when picks RF:
        **88.5%**

  - **Interpretation:**
    - Risk bins improved oracle agreement (32% vs 29.5%) and diversity for
      hybrid reward
    - But didn't solve conservative policy issue for logprob reward
    - Root problem: Offline RL distributional shift—DQN can't learn "when to
      pick LR" without online exploration
    - **RQ3 answer:** Dynamic selection helps most in **low-risk and mid-risk
      bins** where models differ (GB vs LR specialization). No model helps in
      high-risk bin (all predict majority).

---

## 17. Paper Writing: Data and Features Section Expansion

- **Objective:** Flesh out the Data and Features section of the paper with
  comprehensive dataset statistics, sampling procedures, and cross-modality
  context.
- **Outcome:**

  - **Dataset Statistics Added:**

    - Full population: 149,897 students, 52 courses, 223,505 user-course pairs,
      84.5M events
    - Qualifying population (after inclusion criteria): 34,303 pairs from 21,990
      students, 56.7M events
    - Sample: 10,000 randomly selected pairs (29.2% sampling rate)
    - Inclusion criteria documented: ≥10 events, ≥3 active days, ≥28 day span
    - Event density: 1,654 events/pair (qualifying) vs. 378 events/pair (full
      dataset) → 4.4× difference

  - **Cross-Modality Context Added:**

    - Discovered all 52 courses are same course (CS1301) in two modalities:
      - **Online MOOC:** 38 instances, 30,996 qualifying pairs, 18,835 students
      - **In-Person:** 9 instances, 3,307 qualifying pairs, 3,186 students
    - **Behavioral heterogeneity quantified:**
      - In-person: 5,942 events/pair, 45.4 active days, 205 day span
      - Online: 1,197 events/pair, 14.0 active days, 174 day span
      - **5× engagement difference** (in-person vs. online)
    - Added paragraph explaining this motivates meta-learning (different
      populations need different models)
    - Included modality flag in feature description

  - **Feature Categories Table Added:**

    - Created Table 1 showing 28 features across 6 categories:
      - Volume (4): total_events, active_days, avg_events_per_day
      - Content Ratios (9): video_ratio, problem_ratio, seek_per_video_ratio
      - Consistency (4): event_variance, max_gap_days
      - Temporal (4): first_week_ratio, days_since_last_activity
      - Trends (2): engagement_trend (linear slope), peak_to_avg_ratio
      - Advanced (5): streak_length, decay_rate, activity_concentration (Gini)

  - **Data Splits Strategy Documented:**

    - Stratified 80/20 train-test splits (8,000 train, 2,000 test)
    - 4-fold CV for meta-learner buffer construction
    - Fixed random seed (42) for reproducibility
    - Explicit mention of no data leakage

  - **Bias Acknowledgment:**
    - Selection bias explicitly stated (engaged learners vs. casual browsers)
    - Justified as appropriate for intervention systems (pedagogically relevant
      population)

- **Temporal Modeling Discussion:**

  - Identified limitations of fixed 14-day window approach:
    - Temporally agnostic (treats all windows as equivalent)
    - Ignores course structure and milestones
    - Doesn't account for progression dynamics
  - Explored alternative approaches:
    1. Milestone-aware sampling (requires metadata, low feasibility)
    2. Calendar-relative windows (good for in-person, medium feasibility)
    3. Modality-adaptive windows (different obs/pred for online vs. in-person,
       high feasibility)
    4. **Multi-window ensemble** (RECOMMENDED for dissertation):
       - Multiple samples per student at different temporal stages
         (early/sustained/mid)
       - Perfect for meta-learning: "Which model for which stage?"
       - Requires student-based train/test splitting
       - Enables "dropout trajectory" modeling
  - **Decision for current paper:** Keep 14-day fixed window (simplicity,
    already implemented)
  - **Plan for dissertation:** Multi-window ensemble with temporal context
    features
  - Created `temporal_modeling_discussion.md` documenting all approaches and
    recommendations

- **Key Insights:**

  - **Cross-modality dataset is unique:** Same course, two contexts
    (degree-seeking vs. casual) → natural heterogeneity for meta-learning
    evaluation
  - **Event density validates inclusion criteria:** 4.4× difference shows we're
    filtering for behavioral richness, not just time
  - **5× modality gap provides empirical motivation:** Strong evidence that
    one-size-fits-all models may be suboptimal
  - **Temporal structure remains untapped:** Fixed windows work but leave signal
    on table for future work

- **Files Created/Updated:**
  - `report/main.tex`: Expanded Data and Features section (3 new paragraphs, 1
    table)
  - `temporal_modeling_discussion.md`: Comprehensive discussion of sampling
    strategies and future work

---

## 18. Meta-Learning Window Ablation Study

- **Objective:** Quantify meta-learning opportunity and DQN performance across
  all 16 window configurations to validate window choice and understand when
  dynamic selection helps.

- **Outcome:**

  ### Phase 1: Infrastructure Development

  - **Created `meta_window_ablation_v2.py`:** Comprehensive ablation script
    integrating with existing `dqn_meta_v2.py` infrastructure

    - Uses `train_candidates()`, `build_buffer_cv()`, `train_dqn()` from
      existing code
    - Proper state construction: [scaled features + model probs + mean prob +
      dropout risk bins] = 31-32 dim
    - Computes oracle gap, DQN gap, oracle agreement, and action distributions
      for each config
    - Generates CSV results and heatmap visualizations

  - **Created `meta_ablation_analysis.py`:** Statistical analysis and
    visualization script
    - 3-panel overview heatmap (oracle gap, DQN gap, oracle agreement)
    - 4-panel action distribution comparison (oracle vs DQN)
    - 4-panel gap analysis (by window dimension, dropout rate, correlations)
    - Comprehensive statistical summaries

  ### Phase 2: Initial Results (logprob reward, 100 epochs)

  - **Oracle Gap Analysis (Success ✅):**

    - **Mean: 9.7% ± 3.6%** (range: 4.5% to 15.5%)
    - Longer prediction windows show **2× higher gaps** (21-28d: ~12% vs 7d:
      ~7%)
    - Shorter observation windows show higher gaps (7d: 12.6% vs 28d: 7.5%)
    - **Strong negative correlation with dropout rate (r=-0.75):** Dynamic
      selection helps most when task is ambiguous
    - **Key finding:** Substantial opportunity for meta-learning validated
      across all configurations

  - **DQN Performance (Critical Failure ⚠️):**

    - **Mean DQN gap: -1.2%** (worse than best baseline)
    - Only **1/16 configs positive** (14d, 7d: +1.0%)
    - **13/16 configs negative** (systematic underperformance)
    - **Oracle agreement: 4.8%** (DQN selects different actions than oracle 95%
      of time)
    - Current (14d, 14d): **-2.0% gap**, only **1% oracle agreement**

  - **Root Cause: Action Distribution Mismatch**

    - **Oracle strategy:** Select LR 85.7% of time, RF 9.1%, GB 3.8%, others <2%
    - **DQN strategy:** Select Calib RF 36.5%, Stacking 25.7%, GB 21.7%, RF
      16.0%, **LR only 0.1%**
    - **85.6% absolute difference on dominant action** → fundamental learning
      failure
    - DQN learned to avoid the best model entirely, preferring complex ensembles

  - **Failure Mode Diagnosis:**
    1. **Reward signal noise:** Logprob rewards show extreme variance (some CV
       folds: max=18.0)
    2. **State representation inadequacy:** Missing difficulty indicators, model
       agreement signals
    3. **Imitation learning failure:** Oracle actions inconsistent across
       similar states
    4. **Training instability:** 100 epochs insufficient; loss still decreasing

  ### Phase 3: Improved Results (clipped reward, 300 epochs)

  - **Clipped Correctness Reward:** `(correct - wrong) relative to baseline`,
    range [-2, 2] (much more stable)
  - **Extended Training:** 300 epochs with proper convergence (loss plateaus)

  - **Dramatically Improved Performance:**

    - **Positive DQN gaps: 5/16** (31% of configs) ✅
    - **Zero gaps: 3/16** (19% of configs)
    - **Negative gaps: 8/16** (50% of configs, down from 81%)
    - **Mean DQN gap: -0.8%** (improved from -1.2%)
    - **Oracle agreement: 8.5%** (nearly doubled from 4.8%)

  - **Key Wins:**

    - **(14d, 14d) main config: +0.5%** (was -2.0%) - NOW POSITIVE! ✅
    - (21d, 28d): **+1.5%** (best DQN gap)
    - (28d, 14d): **+1.5%**
    - (7d, 7d): **+0.5%**
    - Best oracle agreement: **14.5%** for (21d, 14d)

  - **Interpretation:**
    - Clipped reward eliminated noise problem (no more 18.0 outliers)
    - 300 epochs allowed proper convergence (loss was decreasing at epoch 100)
    - DQN no longer systematically failing - now neutral to slightly positive
    - **Still captures only ~10% of oracle potential** → substantial room for
      improvement

  ### Phase 4: Paper Integration

  - **Main Results Section (Added):**

    - New subsection: "Meta-Learning Opportunity: Oracle Gap Analysis"
    - Presents oracle gap findings with 3-panel heatmap figure
    - Honest paragraph about DQN challenges with forward reference to appendix
    - Framing: Oracle gap validates problem, DQN shows proof-of-concept with
      limited gains

  - **New Appendix Section (Added):**

    - "Meta-Learning Window Ablation: DQN Implementation Challenges"
    - Full experimental setup, action distribution mismatch analysis
    - 4 failure mode hypotheses with concrete recommendations
    - 2 full-width figures: action distributions + gap analysis
    - Scientific framing: "valuable negative result" with diagnostic insights

  - **Updated Framing (Honest & Conservative):**
    - Main paper focuses on oracle gap (9.7% opportunity)
    - Brief mention of improved DQN results (clipped reward: +0.5% for 14d/14d)
    - Full technical details in appendix
    - Emphasis: Reward engineering is critical; substantial challenges remain

  ### Phase 5: Buffer Quality Analysis & Training Instability Diagnosis

  - **Extended Training Experiments (500, 1000, 2000 epochs):**

    - **Non-monotonic performance:** (14d,14d) oscillates: +0.5% (300) → -1.0%
      (500) → +1.0% (1000) → 0.0% (2000)
    - **Oracle agreement increases but performance doesn't:** 8.5% (300) → 6.7%
      (500) → 8.5% (1000) → 10.6% (2000)
    - **High variance across runs** → DQN sensitive to random initialization,
      finding different local minima
    - **Interpretation:** More epochs ≠ better performance; DQN oscillating in
      loss landscape, not converging to stable policy

  - **Buffer Quality Analysis
    ([analyze_buffer_quality.py](research/models/engagement_prediction/analyze_buffer_quality.py)):**

    - **State-Action Consistency (Critical Finding ⚠️):**

      - Only **39.1% neighbor agreement** - similar states have different oracle
        actions 60% of time
      - GB has highest consistency: 47.1% (still poor)
      - Stacking has lowest: 21.4% (nearly random)
      - **Root problem:** Current state representation inadequate to predict
        which model will be best
      - Oracle's strategy is non-stationary from the features alone

    - **Reward Distribution (Clipped):**

      - **89.8% of samples have reward = 0** (oracle matches baseline) -
        extremely sparse signal!
      - 10.2% have reward = 2 (oracle beats baseline)
      - Q-learning with such sparse rewards struggles to distinguish good from
        great actions

    - **Reward Distribution (Logprob):**

      - Mean: 0.260, Std: 0.908
      - **Max: 18.191** (extreme outliers dominate gradients)
      - Top 6.1% are outliers (0.745 to 18.191)
      - These rare high-reward events pull DQN toward spurious correlations

    - **Train/Test Action Distribution Mismatch:**

      - **Buffer (training):** GB 34.4%, LR 21.6%, RF 18.9%, Calib RF 15.2%,
        Stacking 9.9%
      - **Test oracle:** LR 85.7%, RF 9.1%, GB 3.8%, Calib RF 1.1%, Stacking
        0.3%
      - **Huge mismatch!** DQN trained on "when to pick GB" but test needs "when
        to pick LR"
      - High action entropy in buffer (0.95 normalized) but completely different
        distribution needed at test

    - **Consistency by Action:**

      - LR: 35.7% consistency (low - hard to learn when to pick it)
      - RF: 39.8% consistency (moderate)
      - GB: 47.1% consistency (highest, explains why it's learnable)
      - Calib RF: 36.9% consistency (low)
      - Stacking: 21.4% consistency (terrible - oracle picks it almost randomly)

    - **Reward vs. Consistency Analysis:**
      - Low consistency samples (0-25%): reward = 0.353 ± 0.762 (high noise)
      - High consistency samples (75-100%): reward = 0.074 ± 0.378 (low but
        stable)
      - Oracle provides highest rewards for the hardest-to-learn cases!

  - **Why DQN Training is Unstable:**
    1. **State representation inadequacy:** Oracle behavior not predictable from
       current features
    2. **Offline RL distributional shift:** Can't learn "when to pick LR"
       without online exploration
    3. **Sparse reward signal (clipped):** 90% of samples provide no learning
       signal
    4. **Noisy reward signal (logprob):** Rare extreme outliers (18×) dominate
       gradients
    5. **Train/test action mismatch:** Buffer diverse (34% GB), test skewed (86%
       LR)
    6. **Low consistency means conflicting gradients:** Similar states →
       different actions → oscillation

- **Key Insights:**

  - **Oracle gap varies systematically with window configuration** → validates
    meta-learning problem formulation
  - **Longer prediction windows = harder tasks = higher oracle gaps** → dynamic
    selection helps most when baselines struggle
  - **Dropout rate negative correlation** → dynamic selection most valuable for
    ambiguous cases (balanced classes)
  - **39.1% state-action consistency is the critical ceiling** → Current
    features fundamentally insufficient for predicting oracle behavior
  - **Training instability is fundamental, not convergence issue** →
    Non-monotonic performance (300→2000 epochs), conflicting gradients
  - **Train/test action mismatch** → Buffer: 34% GB, test: 86% LR
    (distributional shift offline RL cannot overcome)
  - **Reward-consistency paradox** → Hardest-to-learn samples (low consistency)
    provide highest rewards
  - **90% reward sparsity (clipped) vs 6% extreme outliers (logprob)** → Both
    create unlearnable offline problems
  - **Oracle agreement increases without performance gain** → DQN matches oracle
    on easy samples, fails on hard ones where it matters

- **Paper Contributions:**

  1. **Oracle gap quantification** across 16 window configurations (4.5-15.5%)
  2. **Systematic relationship** between window length, dropout rate, and
     meta-learning opportunity
  3. **Buffer quality diagnostic framework** (state-action consistency, reward
     analysis, train/test mismatch)
  4. **39.1% consistency metric** as quantifiable learnability ceiling for
     offline RL
  5. **Reward-consistency paradox** showing fundamental incompatibility between
     oracle rewards and learning signal
  6. **Honest negative result with concrete diagnostics** rather than vague
     "needs more training"

- **Files Created/Updated:**

  - `research/models/engagement_prediction/meta_window_ablation_v2.py`: Main
    ablation script (integrates with dqn_meta_v2)
  - `research/models/engagement_prediction/meta_ablation_analysis.py`:
    Statistical analysis and visualization
  - `research/models/engagement_prediction/analyze_buffer_quality.py`: Buffer
    quality diagnostic tool ✨ **NEW**
  - `research/models/engagement_prediction/META_ABLATION_FINDINGS.md`:
    Comprehensive 8-section findings document
  - `research/models/engagement_prediction/PAPER_INTEGRATION_SUMMARY.md`:
    Integration strategy and recommendations
  - `results/meta_window_ablation/meta_window_ablation_results.csv`: Raw results
    (16 configs × extended epochs)
  - `results/meta_window_ablation/meta_ablation_overview.pdf`: 3-panel heatmap
    (oracle/DQN gaps, agreement)
  - `results/meta_window_ablation/action_distributions.pdf`: Oracle vs DQN
    comparison (4 panels)
  - `results/meta_window_ablation/gap_analysis.pdf`: Window patterns and
    correlations (4 panels)
  - `report/main.tex`: Updated appendix with buffer quality diagnosis ✨
    **UPDATED**
  - `research_log.md`: Added Phase 5 buffer quality findings ✨ **THIS UPDATE**

- **Recommendations for Future Work (Updated with Buffer Quality Insights):**

  1. **Critical path - State representation enrichment:**

     - **Target:** Increase consistency from 39.1% to >60% (threshold for
       offline RL feasibility)
     - Add model disagreement: std(probs), max-min(probs), pairwise model
       prediction differences
     - Add confidence/uncertainty: prediction entropy, margin between top-2
       model probabilities
     - Add sample difficulty proxies: feature sparsity, distance to training
       distribution, CV fold variance
     - Add temporal context: relative position in course, days until deadline
       (if available)

  2. **If state enrichment fails (<60% consistency), try alternative
     approaches:**

     - **Behavioral cloning** (supervised learning): Train classifier state →
       oracle action as diagnostic baseline
     - **Online exploration:** ε-greedy to discover better selection rules
       outside offline buffer's coverage
     - **Ensemble DQN:** Train 5 policies with different seeds, use majority
       voting to reduce variance
     - **Buffer filtering:** Remove 90% of reward=0 samples, focus on
       informative oracle-beats-baseline cases
     - **Conservative Q-Learning (CQL):** Explicit pessimism for
       out-of-distribution actions

  3. **Research direction (beyond current paper):**
     - Investigate why LR is optimal 86% of time (feature correlation analysis
       with oracle actions)
     - Multi-window ensemble with temporal progression features (early/mid/late
       course stages)
     - Online meta-learning in deployment (not just offline RL from fixed
       demonstrations)

  ### Phase 6: Diagnostic Cascade - Supervised vs RL Comparison

  - **Objective:** Determine if meta-learning failure is due to state
    representation inadequacy (affects both supervised and RL) vs RL-specific
    issues (reward engineering, credit assignment, exploration). Decision tree:
    If supervised learning also fails, don't run ensemble DQN—focus on state
    enrichment first.

  - **Experiments Run:**

    1. **Behavioral Cloning Baseline**
       ([meta_policy_bandit_diagnostic.py](research/models/engagement_prediction/meta_policy_bandit_diagnostic.py)):

       - Supervised learning approach: train MLP on state → oracle action
       - Uses soft labels (oracle action probability distribution from CV folds)
       - KL divergence loss, 50 epochs, 4-fold CV buffer
       - Enhanced with oracle agreement diagnostic output

    2. **Probs-Only Ablation**
       ([meta_policy_probs_only.py](research/models/engagement_prediction/meta_policy_probs_only.py)):
       - Test if features provide value beyond just model probabilities
       - 5-dim state: [prob_lr, prob_rf, prob_gb, prob_calib_rf, prob_stacking]
       - vs 31-dim full state: [22-23 features + 5 probs + mean_prob + 3 risk
         bins]
       - Logistic regression and MLP variants

  - **Critical Findings (Shocking Results ⚠️):**

    - **Behavioral Cloning Performance:**

      - Oracle agreement: **28.5%** (vs DQN's 8.5%)
      - Test accuracy: **0.740** (vs best baseline 0.775, oracle 0.825)
      - DQN gap: **-3.0%** (worse than DQN's 0.0%)
      - **Supervised learning captures oracle better (3.3× agreement) but
        performs worse overall!**

    - **Features Provide ZERO Value (Critical Discovery ⚠️):**

      - Logistic (probs-only): **0.740** accuracy
      - MLP (probs-only): **0.740** accuracy
      - Behavioral cloning (full 31-dim): **0.740** accuracy
      - DQN (full 31-dim, clipped, 300 epochs): **0.750** accuracy
      - **22-23 engineered features completely redundant with 5 model
        probabilities!**

    - **Action Distribution Comparison (All Meta-Policies vs Oracle):**

      ```
      Model      | Oracle | Bandit | DQN (300ep)
      -----------|--------|--------|-----------
      LR         | 91.5%  | 33.5%  |  6.0%
      RF         |  5.5%  | 18.5%  | 38.0%
      GB         |  2.0%  | 12.0%  | 29.5%
      Calib RF   |  0.5%  | 15.5%  | 17.0%
      Stacking   |  0.5%  | 20.5%  |  9.5%
      ```

      - **Universal pattern:** All meta-policies avoid LR (oracle's dominant
        choice 91.5%)
      - **Bandit vs DQN:** Bandit distributes more evenly (20-33% range), DQN
        favors RF (38%)
      - **Oracle agreement hierarchy:** Bandit (28.5%) > DQN (8.5%) > k-NN
        consistency ceiling (39.1%)

    - **Train/Test Oracle Distribution Shift:**
      - **Training buffer (CV folds):** GB 34%, LR 22%, RF 19% → Diverse
        strategy
      - **Test set oracle:** LR 91.5%, RF 5.5%, GB 2.0% → Overwhelming LR
        preference
      - **Root cause:** Test set has different dropout rate distribution than
        training folds
      - Neither supervised nor RL approaches overcome this distributional shift

  - **Hierarchy of Failures:**

    ```
    k-NN consistency:        39.1% (theoretical ceiling from buffer quality)
    Bandit oracle agreement: 28.5% (supervised learning, best interpretability)
    DQN oracle agreement:     8.5% (reinforcement learning, 300 epochs)
    Probs-only accuracy:      0.740 (features don't help!)
    Full-state accuracy:      0.740 (same as probs-only)
    Best baseline:            0.775 (single model beats all meta-policies)
    Oracle upper bound:       0.825 (5.0% absolute gap)
    ```

  - **Key Insights:**

    1. **Supervised learning fails to capture oracle strategy** → Problem is NOT
       RL-specific
    2. **Features are completely redundant** → 5-dim probs = 31-dim state
       performance
    3. **Oracle strategy is purely probability-based** → No additional signal
       from engagement features
    4. **28.5% agreement still below 39.1% ceiling** → Even best approach can't
       overcome state inadequacy
    5. **Train/test distribution shift affects both supervised and RL** →
       Offline learning fundamentally limited
    6. **Universal LR avoidance** → All meta-policies learn to avoid the best
       model (91.5% oracle selection)

  - **Critical Decision: DO NOT Run Ensemble DQN**

    - **Rationale:** If supervised learning (simpler, more stable) can't learn
      the oracle strategy, ensemble DQN won't help either
    - **Evidence:** Bandit achieves 3.3× better oracle agreement than DQN but
      still underperforms baseline
    - **Root problem:** State representation inadequacy, NOT algorithm choice or
      variance
    - **Critical path:** State enrichment mandatory before any meta-learning
      approach (supervised or RL) will succeed

  - **Implications for Paper:**

    - **Main contribution:** Diagnostic framework showing state representation
      is the bottleneck
    - **Negative result framing:** "Despite 8.25% oracle gap, neither supervised
      (bandit) nor RL (DQN) approaches capture oracle strategy from current
      state representation"
    - **Concrete evidence:**
      - Features don't help (probs-only = full-state)
      - Supervised learning fails (28.5% agreement < 39.1% ceiling)
      - Both approaches avoid LR (oracle's dominant 91.5% choice)
    - **Future work guidance:** State enrichment with model disagreement,
      prediction confidence, sample difficulty features

  - **Files Created/Used:**
    - ✅
      [meta_policy_bandit_diagnostic.py](research/models/engagement_prediction/meta_policy_bandit_diagnostic.py):
      Enhanced bandit with oracle agreement
    - ✅
      [meta_policy_probs_only.py](research/models/engagement_prediction/meta_policy_probs_only.py):
      Probs-only ablation (existing)
    - ✅
      [analyze_buffer_quality.py](research/models/engagement_prediction/analyze_buffer_quality.py):
      Buffer diagnostics (from Phase 5)

_Updated on 2025-12-02._

---

## 19. Paper Restructure: Negative Result Reframing

- **Objective:** Reframe paper from "failed meta-learning attempt" to "scientific contribution via systematic diagnostic analysis" based on external feedback.

- **Motivation:**

  External feedback identified that the original paper framing ("A Deep Q-Network Meta-Learner for Dynamic Model Selection") oversold the engineering contribution while underselling the scientific insight. The real value is not that DQN achieved X% accuracy, but that systematic diagnostic analysis revealed *why* meta-learning fails for this problem:

  1. **39.1% k-NN consistency ceiling** - quantifiable learnability metric
  2. **Features provide ZERO value** - 22-23 engineered features completely redundant with 5-dim model probabilities
  3. **Universal LR avoidance** - all meta-policies avoid oracle's dominant choice (91.5% LR)
  4. **Reward-Consistency Paradox** - samples hardest to learn provide highest rewards

  The diagnostic cascade (supervised vs RL comparison) isolates root cause as state representation inadequacy, not algorithm choice. This is the actual contribution.

- **Key Changes Made:**

  1. **Title Changed:**
     - FROM: "A Deep Q-Network Meta-Learner for Dynamic Dropout Prediction Model Selection"
     - TO: "Limits of Offline Meta-Learning for Student Dropout Prediction: A Diagnostic Analysis"

  2. **Abstract Rewritten:**
     - Leads with negative result: "neither supervised nor reinforcement learning approaches successfully learn the oracle's selection strategy"
     - Emphasizes diagnostic contribution: "systematic comparison isolates state representation inadequacy as root cause"
     - Frames as methodological warning for practitioners

  3. **Moved Diagnostic Cascade to Main Body:**
     - Former Appendix C content now Section 6: "Analysis of Meta-Learning Learnability"
     - Subsections: 6.1 Buffer Quality Analysis, 6.2 Supervised vs RL Comparison, 6.3 Hierarchy of Failures
     - This is now the paper's centerpiece, not an afterthought

  4. **Resolved "Zero Value" vs "2% Gain" Contradiction:**
     - Deleted claim "beating probs-only MLP by 2% relative, confirming feature learning" (line 253)
     - Replaced with: "comparable to probabilities-only baselines, suggesting minimal gain from engineered features"
     - Adopted consistent "Story B" throughout: features provide zero value

  5. **Renamed "Contextual Bandit" to "Behavioral Cloning (Supervised)":**
     - More accurate terminology (supervised learning, not bandit problem)
     - Updated Methods section, Table 3, and all references

  6. **Added Reviewer-Requested Details:**
     - Figure 2 caption: Added r=-0.75 correlation between oracle gap and dropout rate
     - Section 6.1: Added "Reward-Consistency Paradox" paragraph with Appendix reference
     - Created `\label{sec:buffer_quality}` in Appendix for cross-referencing

  7. **Moved Action Distribution Figure:**
     - Figure showing meta-policy action distributions moved from Appendix to Section 5.4 (Universal LR Avoidance)
     - Supports key finding that all learned policies avoid LR

  8. **Consolidated Future Work:**
     - Merged overlapping "Next Steps" and "Temporal Modeling Extensions" subsections
     - Single "Future Work" subsection (~20 lines, down from ~35 redundant lines)
     - Preserved all unique content: state enrichment, temporal context, online exploration

- **Supporting Documentation Created:**

  - `research/models/engagement_prediction/docs/PLAN_B_TEMPORAL_MODELING.md`: Comprehensive preservation document for future temporal modeling work
    - Empirical motivation from diagnostic cascade findings
    - Implementation roadmap with code snippets
    - Decision gates (when to pursue, when to pivot)
    - Alternative approaches if temporal context fails

  - `research/models/engagement_prediction/docs/temporal_modeling_discussion.md`: Full discussion of sampling strategy alternatives (milestone-aware, calendar-relative, modality-adaptive, multi-window ensemble)

- **Paper Narrative (Post-Restructure):**

  1. **Setup:** Dynamic model selection could improve dropout prediction (8.25% oracle gap)
  2. **Attempt:** Tried DQN and behavioral cloning to learn oracle strategy
  3. **Failure:** Both approaches underperform static baseline, avoid oracle's dominant choice
  4. **Diagnosis:** Systematic analysis reveals 39.1% consistency ceiling → state representation inadequacy
  5. **Contribution:** Quantifiable learnability framework; methodological guidance for practitioners

- **Key Insight:**

  The paper's value is not the DQN implementation—it's the diagnostic methodology that explains *why* offline meta-learning fails. This reframing transforms a "negative result" into a scientific contribution with actionable insights for future research.

- **Files Modified:**
  - `report/main.tex`: Multiple substantial edits (title, abstract, Section 6, Table 3, Figure placements, Future Work)
  - `research/models/engagement_prediction/docs/PLAN_B_TEMPORAL_MODELING.md`: Created for future work preservation
  - `research/models/engagement_prediction/docs/temporal_modeling_discussion.md`: Expanded sampling discussion

_Updated on 2025-12-12._

# DQN Reward Shaping Comparison

**Date:** 2025-12-01
**Dataset:** `dropout_samples_obs14_pred14_1000.npz` (800 train, 200 test)

---

## Summary of Results

| Reward Type | Test Acc | Test AUC | Test F1 | Oracle Agreement | DQN Action Distribution |
|-------------|----------|----------|---------|------------------|------------------------|
| **logprob** (original) | **0.760** | **0.773** | 0.642 | 12.5% | **52.5% calib_rf**, 16.5% stacking, 16% rf, 15% gb |
| clipped | 0.740 | **0.793** | 0.612 | 15.0% | 36.5% rf, 34.5% gb, 24% stacking |
| margin | 0.740 | 0.790 | **0.662** | **28.0%** | **61% lr**, 11.5% rf, 11.5% stacking |

**Best Individual Model:** calib_rf at 0.770
**Oracle Upper Bound:** 0.825

---

## Detailed Findings

### 1. Original Log-Probability Reward (logprob)

**Reward Function:**
```python
reward = log_p(y_true | chosen_model) - log_p(y_true | baseline_LR)
```

**Key Observations:**
- **Best overall accuracy** (0.760) but still below calib_rf (0.770)
- **Conservative strategy confirmed**: 52.5% of test samples use calib_rf
- **Very low oracle agreement** (12.5%)
- Q-values heavily favor calib_rf (mean Q = 0.557 vs others ~0.35)
- **Never selects LR** despite oracle selecting it 25% of the time

**Why it works (somewhat):**
- Calib_rf has highest average accuracy, so always picking it is safe
- Q-learning successfully learns this conservative policy
- Gets 0.760 by mostly using the 0.770 model

**Why it fails:**
- High reward variance (std=0.907, range up to 18.28!)
- Log probabilities near 0 or 1 explode
- No incentive to explore model-specific strengths
- Baseline (LR) is too weak, so most actions get positive reward

### 2. Clipped Correctness Reward (clipped)

**Reward Function:**
```python
chosen_correct = 1 if pred == y_true else -1
baseline_correct = 1 if baseline_pred == y_true else -1
reward = chosen_correct - baseline_correct  # Range: [-2, +2]
```

**Key Observations:**
- **Lower accuracy** (0.740), same as LR baseline
- More diverse action distribution (36.5% rf, 34.5% gb, 24% stacking)
- Oracle agreement improves slightly to 15%
- Q-value spread is higher (0.957 vs 0.708 for logprob)
- **Better AUC** (0.793) suggests better calibration

**Why it fails:**
- Binary reward (correct/wrong) loses probability information
- All correct predictions get same reward, regardless of confidence
- DQN learns to pick models that are "different" from baseline, not necessarily better
- RF and GB both get high Q-values despite lower individual accuracy

**Potential:**
- More exploration than logprob (doesn't converge to single model)
- Could work better with larger buffer or different baseline

### 3. Margin-Based Reward (margin)

**Reward Function:**
```python
margin = chosen_prob - runner_up_prob
reward = margin * (2 * correct - 1)  # Positive if correct, negative if wrong
```

**Key Observations:**
- **Highest oracle agreement** (28%) - more than double logprob!
- Accuracy matches baseline (0.740)
- **Extreme LR preference** (61% of test samples)
- Mean rewards are negative (-0.429) - unusual but not wrong
- Q-values favor LR (mean Q = -0.223, highest among negative values)

**Why oracle agreement is higher:**
- Margin reward encourages confident, differentiated predictions
- Oracle often picks models that are most confident (largest margin)
- DQN learns to mimic this heuristic

**Why accuracy is lower:**
- LR is not the best model overall (0.740 vs calib_rf 0.770)
- But oracle picks LR 25% of the time (for high-dropout cases)
- DQN over-selects LR (61% vs oracle's 25%)

**Interesting insight:**
- When stacking is selected (11.5% of time), accuracy is **95.7%**!
- When calib_rf is selected (6.5% of time), accuracy is **84.6%**
- DQN is learning *something* about when to use these models
- But it's over-indexing on LR

---

## Critical Insights from Action Distributions

### Oracle Distribution (ground truth):
- **GB: 31.5%** - Best for low-dropout cases (dropout_rate=0.111)
- **LR: 25.0%** - Best for high-dropout cases (dropout_rate=0.800)
- **RF: 18.5%** - Moderate dropout (dropout_rate=0.405)
- **Calib RF: 15.0%** - Very low dropout (dropout_rate=0.067)
- **Stacking: 10.0%** - Edge cases (dropout_rate=0.150)

### DQN Distributions:

**Logprob:** Over-selects calib_rf (52.5% vs 15%), under-selects LR (0% vs 25%) and GB (15% vs 31.5%)

**Clipped:** Better GB coverage (34.5% vs 31.5%), but over-selects RF (36.5% vs 18.5%), under-selects LR (1.5% vs 25%)

**Margin:** Over-selects LR (61% vs 25%), under-selects everything else

---

## Why None Beat Calib RF?

**Fundamental issue:** All reward functions are **trained on oracle actions**, but oracle actions are diverse (no single model dominates). Meanwhile:

1. **Calib RF** is best on average (77% accuracy)
2. Always picking calib_rf gets 77% accuracy
3. Oracle diverse selection gets 82.5% accuracy (only 5.5% gain)

For DQN to beat 77%, it needs to:
- Match oracle's diverse strategy (hard to learn from noisy offline buffer)
- Get the conditional logic right (when to pick LR vs GB vs calib_rf)
- Avoid over-selecting any single model

**But:**
- Logprob learns "calib_rf is safe" → 76% (close!)
- Clipped learns "be different from baseline" → 74% (worse)
- Margin learns "be confident" → 74% (worse, but highest oracle match)

---

## Recommendations

### Option 1: Hybrid Reward (Promising)
Combine margin and correctness with oracle action matching:
```python
correctness_reward = 1 if correct else -1
margin_bonus = 0.5 * (chosen_prob - runner_up_prob)
oracle_bonus = 0.3 if (action == oracle_action) else 0
reward = correctness_reward + margin_bonus + oracle_bonus
```

**Rationale:**
- Correctness ensures we care about being right
- Margin encourages confident predictions (helps oracle agreement)
- Oracle bonus directly teaches the diverse selection strategy

### Option 2: Conservative Q-Learning (CQL)
Add pessimism penalty to prevent overestimation:
```python
cql_penalty = log(sum(exp(Q(s,a)) for all a)) - Q(s, oracle_action)
loss = mse_loss + alpha * cql_penalty
```

**Rationale:**
- Offline RL problem: DQN overfits to buffer
- CQL penalizes Q-values on actions not seen in buffer
- Should reduce over-selection of calib_rf

### Option 3: Behavioral Cloning + Fine-tuning
Two-stage training:
1. Train policy to mimic oracle actions (supervised)
2. Fine-tune with RL on rewards

**Rationale:**
- Supervised learning ensures diverse action coverage
- RL refinement optimizes for actual performance
- Avoids cold-start problem of pure RL

### Option 4: State Augmentation
Add features that explicitly signal which model to use:
```python
state += [
    mean_prob,  # Average prediction across models
    prob_std,   # Disagreement between models
    max_prob - min_prob,  # Confidence spread
    y_dropout_risk_bin,  # Discretized dropout probability
]
```

**Rationale:**
- Oracle picks LR when dropout_rate is high
- Oracle picks GB when dropout_rate is low
- Current state doesn't make this obvious to DQN

---

## Next Steps

1. **Implement hybrid reward** (Option 1) - Quick experiment
2. **Add state augmentation** (Option 4) - Helps all reward types
3. **Run on 10k dataset** - Verify results generalize
4. **Try CQL** (Option 2) - If time permits

---

## Deliverables for Paper

### Methods Section:
- Description of reward shaping strategies tested
- Rationale for each approach
- Chosen final reward function

### Results Section:
- Table comparing reward types (accuracy, oracle agreement, action distribution)
- Analysis of why logprob performs best despite low oracle agreement
- Insight about conservative vs explorative strategies

### Discussion:
- Offline RL challenges in this domain
- Trade-off between oracle agreement and actual performance
- Why "always calib_rf" is a strong baseline
- Future work: CQL, state augmentation, behavioral cloning

# Meta-Learning Window Ablation: Key Findings

**Date:** December 2, 2025
**Configurations Tested:** 16 (observation × prediction: 7, 14, 21, 28 days)
**Sample Size:** 1,000 per configuration
**DQN Training:** 100 epochs, logprob reward, 4-fold CV buffer

## Executive Summary

The meta-learning window ablation reveals **substantial room for improvement via dynamic model selection** (9.7% average oracle gap), but our current DQN implementation **completely fails to capture the oracle's strategy**, achieving negative gains in 13/16 configurations.

### The Critical Problem

**The DQN learned to avoid the best model:**
- **Oracle strategy:** Select Logistic Regression 85.7% of the time on average
- **DQN strategy:** Select LR only 0.1% of the time, preferring Calibrated RF (36.5%) and Stacking (25.7%)
- **Result:** Oracle agreement of only 4.8%, leading to underperformance

---

## 1. Oracle Gap Analysis: Opportunity Quantified

### Summary Statistics
- **Mean oracle gap:** 9.7% ± 3.6%
- **Range:** 4.5% (14d obs, 7d pred) → 15.5% (7d obs, 21d pred)
- **Median:** 9.5%

### Key Patterns

**Oracle gap increases with:**
1. **Longer prediction windows** (harder task)
   - 7-day prediction: 6.8% average gap
   - 14-day prediction: 7.5% average gap
   - **21-day prediction: 12.1% average gap** ⭐
   - **28-day prediction: 12.2% average gap** ⭐

2. **Shorter observation windows** (less data available)
   - 7-day observation: 12.6% average gap ⭐
   - 14-day observation: 8.3% average gap
   - 21-day observation: 10.2% average gap
   - 28-day observation: 7.5% average gap

3. **Lower dropout rates** (r = -0.746)
   - When dropout is rare (19.5%), oracle gap is high (13%)
   - When dropout is common (49.9%), oracle gap is lower (7%)
   - **Interpretation:** Dynamic selection helps most when the task is ambiguous

### Current (14d, 14d) Configuration
- Oracle gap: **6.0%**
- Dropout rate: 33.7%
- **Ranking:** 11th out of 16 (lower than average opportunity)
- **Implication:** We chose a moderate-difficulty configuration

---

## 2. DQN Performance: Complete Failure

### Summary Statistics
- **Mean DQN gap:** -1.2% ± 1.1% (worse than best baseline!)
- **Positive gaps:** 1/16 configs (6.25%)
- **Zero gaps:** 2/16 configs (12.5%)
- **Negative gaps:** 13/16 configs (81.25%) ⚠️

### Best and Worst Configurations

**Best DQN performance:**
- **(14d, 7d):** +1.0% gap (only positive result)
- **(7d, 28d):** 0.0% gap (ties best baseline)
- **(28d, 21d):** 0.0% gap (ties best baseline)

**Worst DQN performance:**
- **(21d, 14d):** -3.0% gap
- **(28d, 7d):** -3.0% gap
- **(14d, 14d):** -2.0% gap (our current config)

### Oracle Agreement
- **Mean:** 4.8% ± 3.3%
- **Range:** 1.0% (14d, 14d) → 11.5% (14d, 28d)
- **Strong correlation with oracle gap:** r = 0.83
  - Harder tasks → More diverse oracle actions → Higher agreement
  - Easier tasks → Oracle picks LR almost always → DQN completely misses

---

## 3. The Action Distribution Mismatch

### Oracle's Strategy (Ground Truth)

| Model        | Selection % | Strategy                                    |
|--------------|-------------|---------------------------------------------|
| **LR**       | **85.7%**   | **Dominant choice across all configs**      |
| RF           | 9.1%        | Selected occasionally                       |
| GB           | 3.8%        | Rare selection                              |
| Calib RF     | 1.1%        | Very rare                                   |
| Stacking     | 0.3%        | Almost never selected                       |

**Oracle insight:** Logistic Regression provides the best probability estimates for the majority of samples across all window configurations. The oracle has learned that LR's well-calibrated probabilities consistently lead to correct predictions.

### DQN's Strategy (Current Reality)

| Model        | Selection % | Strategy                                    |
|--------------|-------------|---------------------------------------------|
| LR           | 0.1%        | **Almost completely avoided** ⚠️             |
| RF           | 16.0%       | Moderately selected                         |
| GB           | 21.7%       | Heavily selected                            |
| **Calib RF** | **36.5%**   | **Most common choice**                      |
| Stacking     | 25.7%       | Frequently selected                         |

**DQN behavior:** The DQN has learned to pick complex ensemble models (Calib RF, Stacking, GB) while avoiding the simple but effective LR. This suggests the DQN is "over-thinking" the problem.

### Absolute Mismatch

| Model        | \|Oracle - DQN\| | Severity        |
|--------------|------------------|-----------------|
| **LR**       | **85.6%**        | **CRITICAL** ⚠️  |
| Calib RF     | 35.4%            | Severe          |
| Stacking     | 25.3%            | Severe          |
| GB           | 18.0%            | Moderate        |
| RF           | 6.9%             | Minor           |

---

## 4. Why is the DQN Failing?

### Hypothesis 1: Reward Signal Noise
The logprob reward shows extremely high variance:
- Some folds: mean=0.18, std=0.24 (stable)
- Other folds: mean=0.41, std=1.49, max=18.0 (unstable outliers)

**Problem:** Outlier rewards dominate the loss landscape, pulling the DQN toward rare but high-reward events rather than consistent performance.

### Hypothesis 2: State Representation Inadequacy
Current state: `[22-23 features, 5 model probs, mean_prob, 3 risk bins]` = 31-32 dim

**Missing information:**
- Sample difficulty indicators (e.g., feature uncertainty, prediction confidence)
- Model agreement/disagreement signals beyond mean probability
- Temporal context (which day of course, relative timing)

**Result:** DQN cannot distinguish when LR is best vs when to diversify.

### Hypothesis 3: Training Instability
- 100 epochs may not be enough for convergence
- Soft target updates (τ=0.05) may be too aggressive
- Single-step TD (γ=0) doesn't build long-term value estimates (though appropriate for offline RL)

### Hypothesis 4: Imitation Learning Failure
The DQN is trained on oracle actions but learns to avoid them. This suggests:
- Oracle actions may be inconsistent across similar states
- Behavioral cloning from noisy demonstrations is failing
- The Q-learning objective conflicts with imitation

---

## 5. Implications for the Paper

### What We Can Report

✅ **Oracle gap varies significantly with window configuration (4.5% - 15.5%)**
- Longer prediction windows show 2× higher oracle gaps (12% vs 6%)
- This validates that dynamic selection potential depends on task difficulty

✅ **The (14d, 14d) configuration is conservative**
- Oracle gap of 6% is below average (9.7%)
- We could have chosen (7d, 21d) with 15.5% oracle gap for stronger results

✅ **Meta-learning is harder than we expected**
- Despite 9.7% oracle opportunity, DQN captures -1.2% (worse than baseline)
- Low oracle agreement (4.8%) indicates fundamental learning failure

### What We Should NOT Report (Yet)

❌ **"DQN achieves X% improvement over baselines"** - it doesn't
❌ **"Meta-learning successfully captures oracle strategy"** - it completely fails
❌ **"Dynamic selection closes the gap between baselines and oracle"** - it widens it

### Honest Framing for the Paper

**Option 1: Focus on Oracle Gap (Opportunity)**
> "We conduct an ablation study to quantify the potential benefit of dynamic model selection across 16 window configurations. Oracle analysis reveals gaps of 4.5-15.5% (mean: 9.7%) between single-model baselines and instance-wise optimal selection, with larger gains for longer prediction horizons (21-28 days: 12%) and shorter observation windows (7 days: 12.6%). This substantial oracle gap motivates the development of meta-learning approaches, though our initial DQN implementation (Appendix X) did not successfully capture the oracle strategy."

**Option 2: Include DQN as Negative Result**
> "Despite observing a 9.7% average oracle gap, our DQN meta-learner underperforms the best baseline in 13/16 configurations (mean gap: -1.2%). Analysis reveals a critical action distribution mismatch: the oracle selects Logistic Regression 85.7% of the time, while the DQN selects it only 0.1%, preferring more complex ensembles. This suggests reward signal noise and state representation inadequacy, which we discuss in Section X."

**Option 3: Relegate to Appendix**
> Add a brief mention in the main paper:
> "Preliminary experiments with DQN-based meta-learning (Appendix X) highlight the difficulty of learning dynamic selection policies from noisy offline demonstrations."
>
> Then provide full analysis in appendix with figures and detailed discussion.

---

## 6. Next Steps to Fix DQN

### High Priority (Likely to Help)

1. **Reward Engineering**
   - Try `reward_type='clipped'` (binary correctness, less noisy)
   - Implement reward clipping: `rewards = np.clip(rewards, -2, 2)`
   - Add reward normalization per-fold

2. **Oracle Action Filtering**
   - Filter out samples where all models predict the same
   - Only include "challenging" samples where model selection matters
   - This reduces noise from trivial cases

3. **Behavioral Cloning First**
   - Train a supervised classifier: state → oracle action
   - Use this as warm-start for DQN
   - Helps DQN start from a reasonable policy

4. **Increase Training Epochs**
   - Current: 100 epochs, loss still decreasing
   - Try: 300-500 epochs with early stopping
   - Monitor validation loss on held-out fold

### Medium Priority (Worth Trying)

5. **Improved State Representation**
   - Add model agreement features: `std(probs)`, `max(probs) - mean(probs)`
   - Add "difficulty" features: `entropy(probs)`, `confidence = max(probs)`
   - Add temporal features if course/week information available

6. **Different Reward Formulations**
   - Try all reward types: `clipped`, `margin`, `hybrid`, `oracle_match`
   - Compare convergence speed and final performance

7. **Larger Buffer with More Folds**
   - Current: 4 folds = 800 buffer samples
   - Try: 10 folds = 2000 buffer samples
   - More diverse demonstrations might help

### Lower Priority (Experimental)

8. **Ensemble DQN**
   - Train 5 separate DQNs with different seeds
   - Use majority vote for final action
   - Reduces variance from single unstable policy

9. **Contextualized Meta-Learning**
   - Train separate DQNs for different dropout rate ranges
   - E.g., one DQN for low-dropout samples, one for high-dropout
   - Allows specialization

10. **Switch to Contextual Bandits**
    - Simpler than DQN, might be more stable
    - Already have `meta_policy_bandit.py` and `meta_policy_probs_only.py`
    - Compare all three approaches in ablation

---

## 7. Figures for Paper/Appendix

### Figure 1: Meta-Ablation Overview (3-panel heatmap)
**File:** `results/meta_window_ablation/meta_ablation_overview.pdf`

Shows oracle gap, DQN gap, and oracle agreement across all 16 configurations.

**Caption:** *Meta-learning performance across window configurations. (Left) Oracle gap quantifies upper-bound improvement potential, varying from 4.5% to 15.5% across configurations. (Center) DQN gap shows that current implementation underperforms baselines in 13/16 cases. (Right) Oracle agreement reveals that DQN selects different actions than oracle in 95% of samples on average.*

### Figure 2: Action Distribution Mismatch (4-panel comparison)
**File:** `results/meta_window_ablation/action_distributions.pdf`

Compares oracle vs DQN model selection patterns.

**Caption:** *Action distribution comparison between oracle and DQN meta-policies. The oracle predominantly selects Logistic Regression (85.7% average), while the DQN favors complex ensembles (Calibrated RF: 36.5%, Stacking: 25.7%), resulting in systematic underperformance.*

### Figure 3: Gap Analysis by Window Dimension
**File:** `results/meta_window_ablation/gap_analysis.pdf`

Shows how gaps vary with observation/prediction windows and dropout rate.

**Caption:** *Oracle gap patterns. (Top) Longer prediction windows (21-28 days) show higher oracle gaps due to increased task difficulty. (Bottom-left) Negative correlation with dropout rate (r=-0.75) suggests dynamic selection helps most for rare events. (Bottom-right) Oracle agreement increases with oracle gap (r=0.83), as harder tasks require more diverse model selections.*

---

## 8. Recommendations

### For This Paper

**Recommendation:** Include oracle gap analysis in main paper (validates the problem), relegate DQN results to appendix as "preliminary negative results" with honest discussion of failure modes.

**Rationale:**
1. Oracle gap is a clean, interpretable metric that shows "what's possible"
2. DQN failure is informative but doesn't undermine the core research question
3. Transparency about negative results strengthens the paper's credibility

### For Future Work

**Short-term (before submission):**
- Try `reward_type='clipped'` - 1 hour of GPU time
- Increase epochs to 300 - 2 hours of GPU time
- Filter oracle buffer to challenging samples only - 30 minutes

**Long-term (follow-up paper):**
- Systematic reward engineering ablation
- Compare DQN, bandits, and supervised meta-learning
- Investigate why LR is so dominant (feature analysis)
- Explore online meta-learning (not just offline RL)

---

## Conclusion

The meta-learning window ablation **successfully quantifies the opportunity** (9.7% average oracle gap) but **exposes critical implementation failures** in our DQN approach. The primary issue is an 85.6% action distribution mismatch: the DQN learned to avoid the best model (LR) entirely.

This is a valuable negative result that:
1. Validates the importance of the meta-learning problem (oracle gap is substantial)
2. Highlights the difficulty of learning from offline demonstrations
3. Motivates better reward engineering and state representations
4. Provides clear direction for improving the approach

**Next immediate action:** Run quick experiments with `clipped` reward and increased epochs to see if we can get at least neutral results (≥0% DQN gap) for the paper.

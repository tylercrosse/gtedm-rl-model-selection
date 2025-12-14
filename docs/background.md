# Background of Concepts

Here are the main _techniques / concepts_ I see that people might need background on:

1. **Problem and data framing (Topic 1)**
2. **Supervised learning basics + metrics (Topic 2)**
3. **Base models (Topic 3)**
4. **Ensembles & stacking (Topic 4)**
5. **Dynamic model selection & meta-learning (Topic 5)**
6. **Sequential decision-making & RL framing (Topic 6)**
7. **Behavioral cloning (Topic 7)**
8. **Offline DQN / Offline RL (Topic 8)**
9. **Ablations & diagnostics (Topic 9)**
10. **Failure modes, distribution shift, and interpretation (Topic 10)**

## **1. Problem Setup & Data: What Are We Actually Predicting?**

The core prediction task is **student dropout** from an online course or platform, using **clickstream data** and basic profile information.

### **1.1 Students as data points**

We treat each _student-course_ pair as an example. For each student i:

- We define an **observation window**, e.g. the first 14 days of activity.
- We define a **prediction horizon**, e.g. "will the student disengage in the next 7 days?" or "will they complete the course?"

So each example is:
($\text{student history in window}, \text{future outcome}) \;\; \to \;\; (\mathbf{x}_i, y_i$)

where:
- $\mathbf{x}_i$ = feature vector summarizing what the student did during the observation window.
- $y_i \in \{0, 1\}$ = label (e.g., 1 = drops out, 0 = persists).

### **1.2 Clickstream sequences → features**

The raw data is a **sequence of events**:
$(e_1, t_1), (e_2, t_2), \dots, (e_T, t_T)$

where $e_k$ is an action like "play_video", "pause_video", "problem_check", "navigate_forum", and $t_k$ is a timestamp.

There are two broad strategies to use this:

1. **Aggregate / hand-crafted features**

Collapse the sequence into a fixed-length vector. Examples:
- Counts: number of videos watched, problems attempted, forum visits.
- Rates: problems per day, active days, time between sessions.
- Recency: how much activity in the last few days vs earlier in the window.
- Course / student context: demographics, course difficulty, etc.

This gives a tabular feature vector $\mathbf{x}_i \in \mathbb{R}^d$.

2. **Sequence models (RNNs/GRUs)**
Feed the event sequence into a recurrent network to learn its own representation of the trajectory:

$$
\mathbf{h}_T = f_\theta\big((e_1,t_1), \dots, (e_T,t_T)\big)
$$

Then use $\mathbf{h}_T$ as input to a final classification layer.

In this paper, both types of models show up: **classical tabular models** on engineered features and **sequence models** on the raw-ish clickstream.

### **1.3 Train/test split and cross-validation**

We want performance estimates that:
- Reflect how the model will behave on **unseen students / courses**.
- Are not overly optimistic due to reusing the same data for training and evaluation.

**Train/test split**:
Split the dataset into disjoint training and test sets (e.g., 80/20). The test set is untouched during model selection and hyperparameter tuning.

**Cross-validation on the training set**:
Use **k-fold cross-validation** (e.g., 4-fold):
- Split training data into 4 folds.
- Train on 3 folds, validate on the remaining one; repeat with each fold as validation.
- Average performance across folds.
Cross-validation is especially helpful when the dataset is not huge and you're tuning a lot of hyperparameters or choosing between multiple base models.

---

## **2. Supervised Learning Refresher**

Dropout prediction is a **binary classification** problem:
- Input: feature vector $\mathbf{x}_i \in \mathbb{R}^d$
- Output: label $y_i \in \{0,1\}$ (e.g., dropout vs non-dropout)
- Model: $f_\theta(\mathbf{x}_i) \approx p(y_i = 1 \mid \mathbf{x}_i)$

We typically train by minimizing some loss function over the dataset:

$$
\min_\theta \; \frac{1}{N} \sum_{i=1}^N \ell\big( f_\theta(\mathbf{x}_i), y_i \big)
$$

For probabilistic classifiers, $\ell$ is often **logistic loss** (a form of cross-entropy).

### **2.1 Evaluation metrics (with imbalance in mind)**

The dataset is often **imbalanced**: many more non-dropouts than dropouts, or vice versa.

- **Accuracy**:

$$
    \text{Acc} = \frac{\#\text{correct}}{\#\text{total}}.
$$

    Easy to understand, but can be misleading with imbalance (predicting "no dropout" for everyone might look good).

- **ROC curve & AUC-ROC**:
    The ROC curve plots:
    - True Positive Rate (TPR) vs False Positive Rate (FPR) as you vary the decision threshold.
        AUC-ROC summarizes this curve into a single number between 0.5 (random) and 1 (perfect).

- **Precision, Recall, PR-AUC (if used)**:
    When the positive class is rare and especially important, PR-AUC can be more informative than ROC-AUC.

In this work, **probability outputs** from models are important, not just "hard" predictions. That's because they drive:
- Risk-sensitive decisions (e.g., who gets interventions).
- Meta-level decisions (e.g., which base model to trust on which student).

---

## **3. Base Models Used in the Paper**

The base models are mostly standard, but it's useful to recall **what they're good at** and how their outputs behave, since later we'll _combine_ and _select_ among them.

### **3.1 Logistic regression**

**Logistic regression** assumes:

$$
p(y=1 \mid \mathbf{x}) = \sigma(\mathbf{w}^\top \mathbf{x} + b)
$$

with $\sigma(z) = 1/(1+e^{-z})$.

Key properties:
- **Linear decision boundary** in feature space.
- Easy to interpret: sign and magnitude of \mathbf{w}_j roughly indicate the direction and strength of feature j.
- Often **well-calibrated**: predicted probabilities are reasonably close to empirical frequencies, especially with regularization.

We frequently add **L2 regularization** on \mathbf{w} to avoid overfitting, especially with correlated or high-dimensional features.

### **3.2 Decision trees**

A **decision tree** partitions the feature space using axis-aligned splits like:
- "num_video_plays $\leq$ 5?"
- "days_active $\geq$ 7?"

Each path from root to leaf represents a conjunction of conditions, and each leaf stores a class distribution or a constant prediction.

Properties:
- Can model **nonlinearities** and **interactions** between features.
- Easy to interpret locally (individual paths).
- High variance if grown deep; easy to overfit without constraints (max depth, min samples per leaf, etc.).

### **3.3 Random Forests**

A **Random Forest** builds many decision trees, each on a bootstrap sample of the data and with random subsets of features considered at each split. The final prediction is typically:
- For classification: **average** of class probabilities across trees (or majority vote).

Intuitively:
- Reduces **variance** through averaging over many diverse trees.
- Handles nonlinearities and interactions well.
- Often gives strong performance "out of the box" with modest tuning.

### **3.4 Gradient Boosting Trees**

**Gradient Boosting** builds trees sequentially. Each new tree tries to correct the errors of the previous ensemble by fitting to the **residuals** (or gradient of the loss):

$$
F_{m}(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \eta \cdot h_m(\mathbf{x})
$$

where:
- $h_m$ is the new tree,
- $\eta$ is a learning rate,
- $F_m$ is the cumulative ensemble at stage m.

Properties:
- Very flexible and powerful for tabular data.
- Can capture subtle patterns and interactions.
- Hyperparameters (tree depth, number of trees, learning rate) strongly affect performance and overfitting.

In practice, this might be implemented with libraries like XGBoost, LightGBM, or scikit-learn's GradientBoostingClassifier.

### **3.5 Calibrated Random Forest**

Some tree-based ensembles (RF, GBM) can produce **poorly calibrated probabilities** out of the box, even if their ranking (AUC) is excellent.

A **calibrated Random Forest** adjusts the predicted probabilities using a separate calibration model, e.g.:
- **Isotonic regression**: a non-parametric, monotone function that maps raw scores to calibrated probabilities.
- **Platt scaling**: a logistic regression on top of the scores.

You fit the Random Forest on a training set, then fit a calibrator on a held-out validation set, and use the composed model at inference time.

Calibration matters here because:
- Later methods treat **model probabilities as features** and combine them.
- Miscalibrated probabilities can mislead both downstream decision rules and meta-models.

### **3.6 Neural models: MLP and GRU**

We also include **neural networks**, playing two slightly different roles.
- **Multilayer Perceptron (MLP)**:
    A feed-forward network operating on the engineered features $\mathbf{x}$.
    - Layers: $\mathbf{x} \rightarrow \text{hidden layer(s)} \rightarrow \hat{y}$.
    - Nonlinear activations (ReLU, etc.) allow flexible decision boundaries.
- **GRU (Gated Recurrent Unit)**:
    A recurrent architecture for sequences:
    At each time step t, the GRU updates its hidden state $\mathbf{h}_t$ based on the current event and the previous hidden state.
    - Captures order and temporal dynamics in the clickstream.
    - You can use $\mathbf{h}_T$ (final hidden state) or some pooling over time as the representation for classification.

Neural models are more expressive, but:
- Need more data to shine.
- Are more sensitive to hyperparameters and optimization details.
- Can overfit or underperform if the features are already very informative and structured (which is common in clickstream summary features).

---

## **4. Ensembles & Static Aggregation**

Once we have several competent base models, a natural question is:

> Instead of picking a single "best" model, can we **combine** them to get something better?

### **4.1 Why ensembles help (bias-variance intuition)**

Different models:
- Capture different aspects of the data.
- Make different mistakes.

If their errors are not perfectly correlated, combining them can:
- Reduce **variance** (averaging out idiosyncratic errors).
- Sometimes reduce **bias** if models complement each other.

### **4.2 Soft voting / averaging probabilities**

The simplest static ensemble is **soft voting**:

Given base models $f_1, \dots, f_K$, each outputting a probability $p_k = f_k(\mathbf{x})$, define:

$$
p_{\text{ens}}(\mathbf{x}) = \frac{1}{K} \sum_{k=1}^K p_k
$$

Then:
- Predict dropout if $p_{\text{ens}} \geq 0.5$ (or another threshold).
- Or use $p_{\text{ens}}$ directly for ranking / risk scoring.

You can also use **weighted** averaging:

$$
p_{\text{ens}}(\mathbf{x}) = \sum_{k=1}^K w_k \, p_k(\mathbf{x}), \quad \sum_k w_k = 1
$$

where weights reflect validation performance of each base model.

Soft-voting ensembles are:
- Simple.
- Often very strong baselines.
- Still **static**: every student gets the _same_ combination rule.

### **4.3 Stacking (a static meta-learner)**

**Stacking** goes a step further: instead of hand-averaging probabilities, train a separate **meta-learner** to combine them.

- Level-0 models: base models $f_1, \dots, f_K$.
- Level-1 model: meta-learner $g$ that takes as input:

$$
    \mathbf{z} = \big(f_1(\mathbf{x}), \dots, f_K(\mathbf{x})\big)
$$
    and outputs a final prediction $g(\mathbf{z})$.

Common choices for g include logistic regression, small MLPs, or tree-based models.

To avoid overfitting:
- Use cross-validation to get **out-of-fold** predictions from base models as training data for g.
- Then retrain base models on full training data and use g at test time.

Stacking is still **static** in the sense that the meta-learner is one global function for all students. But it's already pushing us toward the key ideas in the paper:
- Treat base model outputs as **features**.
- Learn a function that translates those features into a final decision.

Later, in Topics 5-10, we'll go from _one global aggregator_ to **instance-specific** decisions (dynamic model selection), and then to an explicitly sequential / RL framing where choosing a model becomes an _action_ in a broader decision process.

---

## **5. Dynamic Model Selection & Meta-Learning**

Up to now, we've talked about **static** ways of combining models:
- Pick one "best" model and use it everywhere, or
- Use a static ensemble (e.g., averaging probabilities, stacking) that treats **every student the same way**.

Dynamic model selection asks a different question:

> Given _this particular student_ (and their clickstream, features, etc.), **which base model is likely to be most accurate right now?**

Instead of "one-size-fits-all", we want a **per-instance choice**.

### **5.1 From static ensembles to dynamic selection**

Static ensemble (soft voting / stacking):

- Learn a mapping:

$$
    \mathbf{z} = (p_1(\mathbf{x}), \dots, p_K(\mathbf{x})) \mapsto \hat{y}
$$
    where $p_k(\mathbf{x})$ is the probability from base model k.

This mapping is _global_: every student with the same model outputs gets treated the same way, and the ensemble function itself is fixed.

Dynamic model selection:

- Instead of merging the outputs into a single probability, we pick **one** model:

$$
    a(\mathbf{x}) \in \{1, \dots, K\}
$$

    and then use that model's prediction:

$$
    \hat{y} = \mathbf{1}\{p_{a(\mathbf{x})}(\mathbf{x}) \ge \tau\}
$$

    or just interpret $p_{a(\mathbf{x})}(\mathbf{x})$ as the risk score.

So the new object we're learning is a **policy** or **selector**:

$$
\pi(\mathbf{x}) \approx \text{"which model is best for this x?"}
$$

Static ensembles mix; dynamic selection **routes**.

### **5.2 Dynamic Classifier Selection (DCS) as a classical idea**

In the pattern recognition literature, this is called **Dynamic Classifier Selection (DCS)**:
- You maintain a **pool of classifiers** (our base models).
- For each new example, you estimate which classifier is "most competent" in the neighborhood of that example and pick it.

Typical DCS approaches build a notion of a **local region of competence** (e.g., k-nearest neighbors in feature space) and then pick the classifier with the best local accuracy. That's one way to do it.

In the paper, we're doing something more flexible but conceptually similar:
- Use a learned function (meta-model / policy) to decide which base model to trust on each instance.

That's DCS, viewed through a modern ML / meta-learning lens.

### **5.3 Meta-features: what does the selector see?**

We need to decide what **input** this selector gets. Natural candidates:

1. **Student/context features**

    Everything the base models see: demographics, engagement features, recency, etc.

2. **Base model outputs**

    Probabilities $p_k(\mathbf{x})$, margins, entropy, disagreement between models.

3. **Hybrid features**
    - "Confidence" features: how peaked vs flat are the predictions?
    - Simple statistics of disagreement: max-min probability across models, variance, etc.

Call the selector's input $\phi(\mathbf{x})$, the **meta-feature vector**. Then the selector is just a classifier:

$$
\pi(\phi(\mathbf{x})) \in \{1, \dots, K\}
$$

This is a key conceptual move:

> We're now training a model _about models_, using features that describe both the data and how the base models behave on that data.

That's exactly the **meta-learning** view: we're learning **how to choose algorithms** based on the instance.

### **5.4 The Algorithm Selection Problem (meta-learning framing)**

From the meta-learning perspective, we can recast this as:
- We have a set of algorithms (our base models).
- For each problem instance (student), there exists an algorithm that performs best.
- We want to **learn a mapping** from instance characteristics to the best algorithm.

Formally, suppose for each training example ($\mathbf{x}_i, y_i$) we can compute:
- The loss of each base model:

$$
    \ell_k^{(i)} = \ell(f_k(\mathbf{x}_i), y_i)
$$

Then the **oracle choice** for that example is:

$$
a^*_i = \arg\min_k \ell_k^{(i)}.
$$

We don't know $a^*_i$ at test time (we won't know $y_i$), but on training/validation data we _can_ compute these oracle actions. That gives us supervision for a second-level learning problem:
- Input: meta-features $\phi(\mathbf{x}_i)$.
- Label: oracle choice $a^*_i$.

Now we can train a selector \pi to imitate this oracle. That's both:
- An instance of **algorithm selection**, and
- A simple form of **behavioral cloning** (imitation learning) from an oracle (we'll lean into that in Topic 7 later).

### **5.5 Oracle selector and why it's useful**

The **oracle selector** is a conceptual device:
- For each example, it picks the base model with the best actual performance (e.g., lowest loss).
- It has access to the true label y_i, so it's not deployable in reality.
    - It represents an **upper bound**: the best we could possibly do if we were restricted to picking among our existing base models one at a time.

Why it matters:
1. **Performance ceiling**

    If the oracle selector only beats our best single model by a tiny amount, then dynamic selection is inherently limited: the base models don't complement each other much.

2. **Meta-learning supervision**

    You can use oracle choices as "expert actions" to train a policy (meta-model) via supervised learning or RL-style methods.

3. **Sanity check**

    If our learned selector surpasses the oracle (on held-out data), something is weird in our evaluation; if it's much worse, maybe our meta-features aren't informative enough.

So a lot of the conceptual core of the paper is:

> Construct an oracle selector, use it to understand the _potential_ benefit of dynamic selection, and then try to learn a realistic selector that gets as close as possible using only observable features.

---

## **6. Sequential Decision-Making & RL Framing**

So far we've framed the selector as just another classifier:
- Input: $\phi(\mathbf{x})$.
- Output: which base model to use.

You can already do a lot with that. But there's another perspective that becomes useful, especially when:
- You make predictions repeatedly over time (multiple windows per student).
- You care about long-run consequences of decisions, not just instantaneous correctness.

That's where **reinforcement learning (RL)** and **MDPs** show up.

### **6.1 Quick MDP refresher**

A **Markov Decision Process (MDP)** is a standard formalism for sequential decision-making:

An MDP is a tuple ($\mathcal{S}, \mathcal{A}, P, R, \gamma$):
- $\mathcal{S}$: set of states.
- $\mathcal{A}$: set of actions.
- $P(s' \mid s, a)$: transition dynamics; probability of next state $s'$.
- $R(s, a, s')$: reward obtained when taking action a in state s and landing in $s'$.
- $\gamma \in [0,1)$: discount factor.

A **policy** $\pi(a \mid s)$ tells you what action to take in each state (possibly stochastically). The goal is to maximize the expected sum of discounted rewards:

$$
J(\pi) = \mathbb{E}\Big[\sum_{t=0}^{T} \gamma^t R(s_t, a_t, s_{t+1})\Big].
$$

In RL, we **learn** a policy (and possibly value functions like V(s) or Q(s,a)) from data.

### **6.2 Mapping model selection to an MDP**

Now, think about the meta-model selection problem in this language.

A natural mapping is:
- **State** $s$:
    Everything we know when making the decision:
    - Student features, course features.
    - Engineered clickstream features for the current window.
    - Base model outputs (probabilities, confidence, disagreement).
    - Possibly time information (week number, window index).
- **Action** $a$:
    A discrete choice of which base model to use:

$$
    a \in \{1, \dots, K\}
$$

- **Reward** $r$:
    Some function of the correctness and maybe the cost of the chosen model:
    - E.g., $r = 1$ if the selected model predicts the label correctly, 0 otherwise.
    - Or a shaped reward: penalize false negatives more, or add a small cost per action/model.
- **Transition** $P$:
    How the state at the next step depends on the current state and action.
    - If you're making _only one prediction per student_, there isn't really a "next state" in the same episode. This reduces to a **contextual bandit** / one-step MDP.
    - If you're predicting repeatedly along a student's trajectory (multiple windows), you can imagine an episode as the sequence of windows, with the state evolving as the student progresses.

In many educational-prediction setups (including ours), our **actions don't actually affect the underlying student trajectory** in the data we have (we're not intervening, just predicting). That means the transitions are "off-policy logged behavior" of the platform, not influenced by our policy. Conceptually, though, the framing is still:

> State = features + base model outputs.
> Action = pick a model.
> Reward = how good the chosen model was.

From this viewpoint, our dynamic selector **is a policy** in an MDP.

### **6.3 Contextual bandit vs full RL**

Two possible regimes:
1. **Contextual bandit / one-step RL**
    - For each state s, you pick one action a, get reward r, and the episode ends.
    - No next state matters; there's no long-term planning.
    - Objective: maximize expected immediate reward $\mathbb{E}[r]$.

    This is essentially what we get if we focus on one prediction per student-window and don't model downstream effects. The RL machinery collapses to something extremely close to supervised/meta-learning on (state, action, reward) triples.

2. **Full RL / multi-step MDP**
    - You treat each student's timeline (or a population-wide process) as a sequence:

$$
        s_0, a_0, r_0, s_1, a_1, r_1, \dots
$$

    - Your policy at step t could affect not only immediate accuracy but also the future state (e.g., which intervention is triggered, how a student engages afterward, etc.).
    - Objective: maximize long-run outcomes, e.g., final course completion, total engagement, etc.

Our paper likely lives closer to the **contextual bandit / one-step** side (since model choice doesn't change the underlying logged trajectory), but using RL framing and tools (e.g., Q-learning, DQN) to:
- Handle discrete actions (models).
- Learn from logged data (offline RL).
- Potentially extend to more sequential, intervention-based settings later.

### **6.4 Meta-policies and Q-functions**

In RL lingo, we can define a **Q-function**:

$$
Q^\pi(s, a) = \mathbb{E}\Big[\sum_{t=0}^T \gamma^t r_t \,\Big|\, s_0 = s, a_0 = a, \pi\Big]
$$

In the simplest one-step setting with reward r defined as prediction correctness:
- $Q(s,a)$ ≈ probability that base model a will be correct on a student in state s.
- The optimal policy simply picks:

$$
    \pi^*(s) = \arg\max_a Q^*(s,a)
$$
    which is exactly the "pick the best base model for this student" rule.

So whether you think in terms of:
- Meta-learning a classifier that outputs $a^*$, or
- RL learning a Q-function and then choosing $\arg\max_a Q(s,a)$,

we're doing essentially the same thing in the one-step case. The RL framing just generalizes more naturally to:
- Non-binary rewards.
- Costs for using certain models.
- Truly sequential settings where actions alter future states.

### **6.5 Why use an RL framing at all?**

A few reasons it's helpful conceptually (and potentially practically):

1. **Unifies selection and control**
    You can extend from "which model should I trust?" to "which _action_ should I take in this learning platform?" (recommend videos, send reminders, adapt difficulty, etc.) within the same formalism.

2. **Handles discrete actions cleanly**
    Selecting among K base models is a small discrete action space: perfect for Q-learning / DQN-style methods.

3. **Ready-made algorithms**
    There is a large toolbox for learning policies from logged data:
    - Q-learning, Fitted Q-Iteration, DQN in the deep RL world.
    - Off-policy evaluation methods tailored to behavior data.
4. **Forward compatibility**
    Even if our current dataset only supports a myopic view (one-step accuracy), the RL framing makes it very clear how our method could plug into a future setting where model choices actually _drive_ interventions that affect student trajectories.

So, in summary:
- Topic 5: We take static ensembles and turn them into **per-student routing** among base models using meta-features and an oracle-derived target.
- Topic 6: We reinterpret that routing as a **policy** in a decision process (MDP), with state = features + model outputs, action = chosen model, reward = correctness (or more general utility), and then optionally bring in RL tools to learn that policy from data.

---
## **7. Behavioral Cloning: Learning to Imitate the Oracle**

By now we have:
- A pool of base models $f_1, \dots, f_K$.
- For each training example ($\mathbf{x}_i, y_i$), we can compute how well each model did.
- An **oracle selector** that, in hindsight, picks the best-performing model per example:

$$
    a^*_i = \arg\min_k \ell\big(f_k(\mathbf{x}_i), y_i\big)
$$

So for each example, there is an **expert action**: "use model $a^*_i$ here".

Behavioral cloning is the simplest way to turn those expert actions into a policy.

### **7.1 What is behavioral cloning?**

In RL / imitation learning, **behavioral cloning (BC)** is just:

> Take a dataset of state-action pairs from an expert, and train a supervised model to predict the expert's action from the state.

Formally:
- You're given examples $\{(s_i, a_i^*)\}_{i=1}^N$ from an expert policy $\pi^*$.
- You learn a policy \hat{\pi} by solving:

$$
    \min_{\pi} \frac{1}{N} \sum_{i=1}^N \ell\big(\pi(s_i), a_i^*\big),
$$

    typically with cross-entropy if $a_i^*$ is a discrete action label.

There's no Bellman equation, no discount factor, no future returns, just plain supervised learning.

In our setting:
- **State** $s_i$ is our meta-feature vector $\phi(\mathbf{x}_i)$ (student features, model outputs, etc.).
- **Action** $a_i^*$ is the oracle's choice of base model for that example.

So we can directly apply BC: treat oracle-selected model IDs as labels and train a classifier to predict them.

### **7.2 Why behavioral cloning makes sense here**

We're trying to approximate:

$$
\pi^*(s) = \arg\min_k \ell\left(f_k(\mathbf{x}), y\right)
$$

but at test time we don't know y. However:
- On training/validation data, we _do_ know y, so we can compute $\pi^*(s_i)$ exactly.
- We can then train $\hat{\pi}$ to approximate $\pi^*$ using only observable features $s_i$.

So:
- Oracle = "best possible per-instance choice, but uses future information (true label) we don't have at deployment."
- BC policy = "approximation to the oracle that uses only what we can observe at selection time."

This is an instance of **imitation learning**, but with a twist: the "expert" is synthetic (our oracle), not a human.

### **7.3 How BC differs from direct supervised meta-learning**

If you squint, BC looks a lot like the meta-learning story from Topic 5:
- In both cases, we have meta-features $\phi(\mathbf{x})$.
- We train a classifier that outputs a base-model index.

The subtle difference is:
- In pure meta-learning, you might define labels in various heuristic ways (e.g., "which model has lowest validation loss on this segment of data" or optimize for some ensemble accuracy directly).
- In BC, the labels are **explicitly treated as actions from an expert policy** in an MDP/bandit setting.

That conceptual shift matters once you introduce RL machinery:
- BC becomes the **imitation-learning baseline**: "What if we just copy the expert's choices?"
- RL methods (like DQN) become: "What if we directly optimize for reward instead of merely copying the expert?"

We'll later compare BC against RL-style selectors that might, in principle, surpass the oracle (e.g., by learning smoother tradeoffs, handling noise in the oracle, or using different reward structures).

### **7.4 Practical bits in our context**

A BC pipeline for model selection usually looks like:

1. **Compute oracle actions**:
    - Using cross-validation or a held-out set, for each example compute losses for all base models and pick $a_i^*$.
2. **Build meta-features**:
    - Concatenate student features and base model outputs (and optionally disagreement features) into $\phi(\mathbf{x}_i)$.
3. **Train a classifier**:
    - Input: $\phi(\mathbf{x}_i)$
    - Label: $a_i^*$
    - Loss: cross-entropy over K classes (one per base model).
4. **Deploy**:
    - At test time, compute $\phi(\mathbf{x})$, get $\hat{a} = \hat{\pi}(\phi(\mathbf{x}))$, then use base model \hat{a}'s prediction.

This is the "RL-adjacent" part: we're already talking about states, actions, and a policy, but the learning is purely supervised.

---

## **8. Offline DQN / Offline RL: Learning Q(s, a) from Logs**

Behavioral cloning is nice, but it has a limitation:

> It only learns to **imitate** the oracle; it doesn't care about reward directly, and it can't easily reason about what happens if the oracle is noisy or suboptimal.

Reinforcement learning, in contrast, tries to learn from **rewards**. In our setting, we have something very close to a contextual bandit:
- Each example gives us:
    - State: $s = \phi(\mathbf{x})$
    - Action: base model chosen (potentially many in training, one we'll choose at test time)
    - Reward: did this model get the label right?

That's prime territory for **offline RL** with a Q-function.

### **8.1 Quick Q-learning and DQN refresher**

Recall from Topic 6:

- $Q^\pi(s,a)$ = expected discounted return if you start from state s, take action a, and then follow policy $\pi$.

In full Q-learning, the **Bellman optimality equation** says:

$$
Q^*(s,a) = \mathbb{E}\big[r + \gamma \max_{a'} Q^*(s', a') \,\big|\, s,a\big].
$$

We can use this as a regression target:

- Given a dataset of transitions (s,a,r,s'), we train a function approximator Q_\theta(s,a) to minimize:

$$
\big( Q_\theta(s,a) - [r + \gamma \max_{a'} Q_{\theta^-}(s', a')] \big)^2,
$$

where $\theta^-$ are parameters of a **target network** (a lagged copy of $\theta$) to stabilize learning.

A **Deep Q-Network (DQN)** is just Q-learning with a deep neural network as the Q-function.

### **8.2 What "offline" means**

Standard Q-learning assumes you can **interact with the environment**:
- Choose actions,
- Observe next states and rewards,
- Update your Q-function as you go.

In **offline RL** (also called batch RL):
    - You only have a **fixed dataset** of transitions collected by some behavior policy (e.g., historical logs).
- You're not allowed to interact with the environment to gather new data.
- You must learn a policy solely from that batch.

In our setup, that dataset comes from:
- Historical student trajectories and base-model predictions,
- Possibly constructed through cross-validation so we can get out-of-sample predictions for each base model.

So we're in a classic offline RL scenario: all learning is done "after the fact" on logged data.

### **8.3 Specialization to our setting: one-step,** $\gamma$ = 0

Now, here's the big simplification in our paper:
- We're effectively in a **one-step decision** setting.
- We care only about **immediate reward**: did the chosen model get this prediction right?

That means:
- There is no meaningful "future", in the sense of downstream states whose rewards depend on our current action.
- So we can set $\gamma$ = 0.

Then the Bellman target simplifies:

$$
Q^*(s,a) = \mathbb{E}[r \mid s,a]
$$

and the training target becomes:

$$
y = r.
$$

In other words, we're just doing **supervised regression** from $(s,a)$ to the one-step reward $r$:
- For each example:
    - Construct state $s = \phi(\mathbf{x})$.
    - For each action a (base model), compute reward r = 1 if $f_a(\mathbf{x})$ predicted correctly, else 0.
- Train a network $Q_\theta(s,a)$ to minimize:

$$
    \big( Q_\theta(s,a) - r \big)^2
$$

This looks like Q-learning, but in this setting it's mathematically equivalent to learning:

$$
Q(s,a) \approx \Pr[\text{model } a \text{ predicts correctly} \mid s].
$$

At deployment time, our policy is:

$$
\pi(s) = \arg\max_a Q_\theta(s,a),
$$

which is exactly "pick the model that the Q-network thinks has the highest probability of being correct in this state".

So:
- BC: imitates oracle's chosen action.
- "Offline DQN with \gamma = 0": directly estimates expected reward of each action and picks the best.

The algorithms look different; the objective is subtly different; the emergent policies can differ, especially if the oracle labels are noisy.

### **8.4 Why still call it DQN / Q-learning?**

Even with $\gamma = 0$, using a DQN-style architecture can be useful:
- You share parameters across actions via the network, typically with output dimension K (one Q-value per model).
- You might still use:
    - A target network (for stability, even though the target is just r).
    - A replay buffer if you were in an interactive setting (less critical when you just sweep once through a static dataset).
- It keeps the door open to **extend** to multi-step settings:
    - Next state s' becomes the next window for that student,
    - Reward could be something like improvement in long-term engagement,
    - Then \gamma > 0 becomes meaningful.

So in our paper, the "DQN" label is partly about:
- Reusing the standard deep RL pattern (network of shape $(s) \to \mathbb{R}^K$),
- Positioning the method as an RL-style meta-policy learner,
- Making the method conceptually extensible to true sequential control over learners.

### **8.5 How offline data is constructed here**

Practically, our offline dataset of transitions might look like:
For each example $(\mathbf{x}_i, y_i)$:
1. Compute **state**:
    - $s_i = \phi(\mathbf{x}_i)$: student features + base model outputs.
2. For each action $a \in \{1, \dots, K\}$:
    - Compute action-specific reward:

$$
        r_i(a) = \begin{cases} 1, & \text{if } f_a(\mathbf{x}_i) \text{ predicts } y_i \text{ correctly}\\ 0, & \text{otherwise.} \end{cases}
$$

3. Store tuples $(s_i, a, r_i(a))$ into our training set for Q-learning.

This is a bit different from classic logged bandits, where you only see the reward for the action actually taken. Because we have all base models and the ground-truth label, we can compute **counterfactual rewards** for all actions offline (for this very specific reward definition).

So from an RL perspective, we're extremely lucky: we get full-information feedback for all actions on each state.

That means Q-learning is almost overkill, it's more like multi-output regression, but:
- The RL framing is still correct (we are estimating Q(s,a)),
- And again, it scales conceptually to settings where full counterfactual rewards aren't available.

### **8.6 Comparing BC and Offline DQN in this environment**

Summarizing the differences:
- **Behavioral Cloning (BC)**:
    - Labels: oracle actions $a^*_i$.
    - Objective: minimize misclassification of the expert's action.
    - Indirectly optimizes reward (good if oracle is good).
    - Ignores the magnitude/structure of rewards for non-oracle actions.
- **Offline DQN (with** $\gamma = 0$**)**:
    - Labels: reward $r_i(a)$ for each action.
    - Objective: minimize squared error between $Q(s,a)$ and realized reward.
    - Directly optimizes expected correctness; doesn't rely on the oracle being perfect.
    - Can exploit structure across actions (e.g., if some models are systematically better for certain states).

In practice, we can:
- Use the oracle to understand the **headroom** dynamic selection has.
- Use BC to get a simple meta-policy baseline.
- Use Q-learning/DQN to see if directly modeling $Q(s,a)$ yields improvements or behaves differently under shift.

---

## **9. Ablations & Diagnostics**

Once we've built all these models and meta-policies, we still don't really _know_ what's going on until we start poking at the system. That's what ablations and diagnostics are for:

> Turn knobs off and on, cut pieces out, and see what actually matters.

Think of this as the "what's doing the real work?" section.

### **9.1 Window configuration ablation**

We don't have to fix the observation window to 14 days. We can treat **window length** as a design choice, then empirically test how sensitive performance is to that choice.

Typical setup:
- Try multiple observation windows: e.g. 7, 14, 21, 28 days.
- For each window length:
    - Recompute features (counts, recency, etc. now defined over that window).
    - Retrain base models and meta-models.
    - Evaluate on a consistent test protocol.

We're asking:

> How much history do we actually need to predict dropout well?

There are a few common patterns:

1. **Monotonic improvement, then plateau**

    Performance improves as the window grows (more evidence about the student), then stabilizes:

    - Very short windows (7 days): too little signal.
    - Medium windows (14-21 days): sweet spot.
    - Long windows (28+): diminishing returns; maybe slight overfitting or stale info.
2. **Early peak, then decline**

    Performance peaks at a moderate window size, then drops:

    - Longer windows might dilute "early behavior" signals with noise.
    - Students who are already stable by day 14 don't add much extra information afterward.
    - Feature definitions (e.g., rates, recency) might blur useful patterns when averaged over too long a period.
3. **Flat-ish curve**

    If performance barely changes, that suggests:

    - Most predictive signal is in early behavior.
    - Or features are constructed in a way that's relatively insensitive to window length (e.g., heavy use of early-recency features).

Interpretation:
- If performance **jumps** going from 7 → 14 days, that tells instructors: _"You probably need at least two weeks of data before making decent dropout predictions."_
- If performance is similar at 14 vs 28 days, you can argue: _"Using shorter windows is fine; you don't need full-course history for this kind of model."_
- For our meta-policy story, it also tells us whether **dynamic selection benefits depend on how much history is available**.

### **9.2 Feature ablations**

Ablations are the lab version of "what if we remove this brain region and see what happens."

Two especially useful ones in our setting:

#### **(a) Probabilities-only ablation vs full features**

Here the question is:

> Suppose my meta-policy only sees the base models' probability outputs: no student features, no clickstream aggregates. How much performance can I get?

Concretely:
- **Full model**:
    Meta-features = {student features + clickstream features + base model probs + disagreement statistics + …}
- **Probs-only ablation**:
    Meta-features = {base model probability outputs only}.

Why this is interesting:
- If probs-only performs **almost as well** as full features, then:
    - The base models' outputs already summarize most of the useful information.
    - The meta-policy is mostly learning to interpret confidence and disagreement patterns.
    - Student-level features are adding marginal value.
- If probs-only is **much worse**, then:
    - Student/context features carry important information for which model to trust.
    - We really are doing something beyond "clever averaging of probabilities".

This also says something about how "compressed" the useful signal is in our base models.

#### **(b) Group-wise feature ablations**

We can group features into semantically meaningful sets:
- Demographics (age, background).
- Course metadata (difficulty, category).
- Engagement volume (counts of interactions).
- Temporal structure (recency, gaps between sessions).
- Assessment behavior (problem attempts, correctness).
- Model outputs (probabilities, entropy, disagreement).

Then we do ablations like:
- Remove one group at a time and retrain.
- Or build models with **only** one group.

Interpretation:
- If removing a group causes a big performance drop, that group is **important**.
- If using only a group gives decent performance, that group is **self-sufficient**.

Caveats:
- Features are correlated. Removing one group can shift how other groups are used.
- We should _retrain_ models for each ablation; just zeroing features at test time is misleading.

Still, this gives a nice, interpretable story:

> "Model selection performance is driven largely by recency and assessment behavior; demographics add little; disagreement among models is useful in these specific regimes…"

### **9.3 Feature importance**

Feature importance is our way of peeking inside models to see what they're actually using. With tree-based models, we get this almost for free.

#### **(a) Tree-based feature importance**

For Random Forests / Gradient Boosting, common importance metrics include:
- **Impurity decrease** (a.k.a. Gini importance):
    - Each split that uses feature j reduces some impurity measure (Gini, entropy).
    - Sum up those reductions, weighted by how many samples pass through the split.
    - Features that appear often and split high up in the trees tend to get high importance.
- **Permutation importance** (more robust):
    - After training, shuffle one feature column at a time and measure how much performance drops.
    - The bigger the drop, the more important that feature is.

You can apply these either to:
- Base models (e.g., what features matter for predicting dropout overall?), or
- Meta-models (e.g., what features matter when choosing which base model to trust?).

The latter is particularly interesting:
- High importance for "entropy of model X" → meta-policy is using "how uncertain X is" as a routing signal.
- High importance for "course difficulty bucket" → different models shine in different course regimes.

#### **(b) Logistic coefficients as a proxy**

For logistic regression models, you can use the learned weights $\mathbf{w}$ as a crude importance measure:
- Larger absolute value $|w_j| →$ stronger effect of feature j on the log-odds.
- Sign of $w_j$:
    - Positive → larger feature value increases dropout probability.
    - Negative → larger feature value decreases dropout probability.

Caveats:
- Features need to be **standardized** (e.g., zero-mean, unit-variance) to compare magnitudes sensibly.
- Correlated features can make coefficients unstable (multiple features sharing the same effect).

Still, it's a nice interpretability tool, especially if our meta-learner is a logistic regression over base model probabilities and a few summary features.

---

## **10. Failure Modes, Distribution Shift, and Interpretation**

Finally, the "what can go wrong and what not to overclaim" section.

It's tempting to stare at a table of AUCs and declare victory. But in a real system, there's a layered structure to what can fail.

### **10.1 Hierarchy of failures**

Think of our system as having at least two layers:
1. **Base models** $f_1, \dots, f_K$
2. **Meta-policy** $\pi$ (selector or ensemble)

The overall performance is bounded by what these layers can express.

#### **(a) Base model limitations**

If all our base models are weak in some region of the data, meta-learning can't magically fix that:
- If the features $\mathbf{x}$ simply don't contain enough information to distinguish dropouts from non-dropouts (Bayes error is high), no combination of models will do well.
- If every base model has **systematic blind spots** (e.g., they all underperform on low-activity students), the selector can't pick a model that doesn't exist.
- If all base models are highly similar (same architecture, same data, minor hyperparameter tweaks), then:
    - The oracle selector's performance will only slightly exceed the best single model.
    - There's little headroom for dynamic selection to exploit.

So one key diagnostic is:

> How much better is the oracle selector than the best single model?

If the answer is "not much," the primary failure is at the **base model** layer.

#### **(b) Meta-policy limitations**

Even if the base models complement each other nicely, the meta-policy might still underperform the oracle because:
- Meta-features $\phi(\mathbf{x})$ are missing key signals that would tell us _when_ to trust which model.
- The meta-model is underpowered (too simple) or overfitting (too complex, not enough data).
- Training labels (oracle choices) are noisy:
    - For some examples, multiple models tie.
    - Small stochastic differences in training lead to unstable oracle assignments.

So we can think of:
- **Base model ceiling**: what's possible if we magically always pick the right base model?
- **Meta-policy gap**: how close the learned policy gets to that ceiling.

Our ablations and oracle comparisons are really about measuring that hierarchy.

### **10.2 Distribution shift**

Real educational platforms are not stationary. We see **distribution shift**:
- New courses with different structure and difficulty.
- Different cohorts (e.g., summer vs fall students).
- Policy changes (new grading schemes, platform UX changes).
- External events (e.g., pandemic) changing behavior patterns.

Loosely, the training distribution $p_{\text{train}}(\mathbf{x}, y)$ is different from the test distribution $p_{\text{test}}(\mathbf{x}, y)$.

#### **(a) Why a universal logistic regression can fail under shift**

A "universal" logistic regression, trained on pooled data across many courses and cohorts, learns **one global linear decision boundary** in feature space.

That can be brittle under shift, for reasons like:
- Features that were predictive in one course (e.g., video watch count) may be less so in another (e.g., text-heavy course with few videos).
- The base rates of dropout change across cohorts.
- Feature relationships can flip sign (Simpson's paradox type situations).

So a single global model may:
- Overfit majority regimes and underperform on minority or shifted regimes.
- Produce miscalibrated probabilities in new contexts even if ranking (AUC) is okay.

#### **(b) Static vs dynamic strategies under covariate shift**

Under **covariate shift** (when $p(\mathbf{x})$ changes but $p(y \mid \mathbf{x})$ mostly doesn't):
- Static strategies (a single global model or static ensemble) essentially say:
    - "One set of weights should work for everyone, all the time."
- Dynamic model selection says:
    - "The mapping from features to dropout is piecewise; different models specialize in different regions of feature space or different regimes (courses, cohorts, behavior profiles)."

So in principle:
- Dynamic strategies can **adapt per-instance**: the policy might learn, for example, that:
    - On certain course types, tree-based models generalize better.
    - For low-activity students, a simple calibrated model is more reliable.
    - For highly active, advanced courses, a sequence model shines.

But this isn't free:
- If the meta-policy was trained on past distributions, it can also **overfit to old patterns of which model to trust**.
- Under shift where all base models degrade in similar ways, dynamic selection offers limited help.
- If the meta-features themselves shift (e.g., new event types, new grading patterns), the policy may route decisions inappropriately.

So under shift, dynamic selection is a more flexible tool, but also more ways to get things wrong.

### **10.3 Scientific / educational implications**

Pulling back from the technical details, what does all this mean for _using_ these models in practice?

#### **(a) Limits of prediction quality**

Even with all the machinery (ensembles, meta-learning, RL-ish selectors), there are structural limits:
- **Bayes error**: some students just look identical in the observable features but behave differently in the future.
- **Label noise**: dropout labels can be ambiguous:
    - A student might "drop out" due to reasons unrelated to engagement signals (illness, job change, etc.).
- **Feature ceiling**: if the platform doesn't log certain types of behavior (e.g., offline studying, reading printed materials), those can't be captured.

So even a very fancy model might only yield modest absolute gains over strong baselines.

#### **(b) Danger of over-interpreting small gains**

Academic ML loves squeezing out small deltas in metrics:
- +0.01 AUC-ROC
- +1-2% accuracy
- Tiny improvements in calibration

On paper, those are publishable; in practice, the implications can be murky:
- If our error bars overlap, that improvement might be within noise.
- Even if statistically significant, the **practical** effect depends on how predictions are used:
    - Are these models triaging human support staff?
    - Triggering automated interventions?
    - Only generating dashboards and risk scores?

For educational stakeholders, the questions are more like:
- How many additional at-risk students can we correctly flag at a fixed false-alarm rate?
- Does this change **who** gets flagged, not just how many?
- Are the changes robust across courses and cohorts?

Our ablations and oracle comparisons help answer:
- Is the complexity of dynamic selection worth it?
- Are we genuinely exploiting heterogeneity and specialization among base models?
- Or are we just adding machinery for a marginal gain that's fragile under shift?

Framed well, the conclusion is sober and honest:

> Dynamic model selection and RL-flavored meta-policies can extract extra performance by tailoring which model we trust for which student, but they're constrained by the quality and diversity of the base models, the information in the features, and the stability of the data distribution. Gains should be interpreted cautiously and in the context of concrete educational decisions, not just leaderboard deltas.

---

## **11. Survival Modeling Background**

The classifier story answers “Given what we know by day $t$, will this student eventually drop out?” Survival analysis asks “_When_ do students drop out, and how does that timing differ across groups or features?” That complements the supervised and meta-learning work with time-to-event insight.

### **11.1 Core survival concepts**

- **Time-to-event:** $T$ = time from enrollment/start until dropout; censored if the course ends before dropout is observed.
- **Survival function:** $S(t) = \Pr(T > t)$ = fraction still active at time $t$.
- **Hazard:** $h(t) = \lim_{\Delta t \to 0} \frac{\Pr(t \le T < t + \Delta t \mid T \ge t)}{\Delta t}$, the instantaneous dropout risk given survival to $t$.
- **Right censoring:** Active at the end of the observation window ⇒ contributes information up to that time but is not counted as a dropout.

### **11.2 Kaplan–Meier survival curves**

- Estimate $\hat{S}(t)$ as a step function: at each event time $t_{(j)}$, with $d_j$ dropouts and $n_j$ at risk, update $\hat{S}(t) = \prod_{t_{(j)} \le t} (1 - d_j / n_j)$.
- Stratify by modality (e.g., online vs in-person) to visualize timing differences (e.g., faster early dropout in MOOCs, slower decline in in-person).
- Reading the plot: vertical axis = proportion still active; horizontal axis = days since start. Diverging curves signal modality-linked timing differences and justify modality-aware features or policies.

### **11.3 Cox proportional hazards model**

- Model: $h(t \mid \mathbf{x}) = h_0(t) \exp(\beta^\top \mathbf{x})$ with baseline hazard $h_0$ and covariates $\mathbf{x}$.
- **Hazard ratio (HR):** $\exp(\beta_j)$ for feature $x_j$; HR < 1 protective, HR > 1 risk-increasing; CIs crossing 1 indicate uncertainty.
- Assumption: proportional hazards (multiplicative, time-constant effects). Good first approximation for dropout; can be checked with standard diagnostics.
- Interpretation aligned with our LaTeX forest plot: higher engagement volume/active days (HR < 1) are protective; long gaps/inactivity (HR > 1) increase risk.

### **11.4 Cohort-level dropout trajectories**

- Cumulative dropout curves plot $1 - \hat{S}(t)$, the fraction who have dropped by time $t$ (stakeholder-friendly complement to survival curves).
- Useful for spotting intervention windows (e.g., spikes between days 7–21) and for communicating modality differences (“By day 60, ~70% of online vs ~40% of in-person have dropped”).

### **11.5 How survival modeling complements the rest**

- Validates feature choices (counts, recency, gaps) and modality effects seen in supervised/meta-learning.
- Highlights when dropout happens, informing policy timing and potential window-specific selectors.
- Provides a sanity check: features that matter in supervised models should show coherent HRs in Cox and divergence in Kaplan–Meier curves.

### **11.6 How we used this in the paper**

- **Kaplan–Meier curves (Figure: survival_curves_by_mode.png):** Showed modality-separated survival, quantifying faster early dropout in online/MOOC cohorts and motivating modality-aware features/policies.
- **Cox forest plot (Figure: cox_forest_plot.png):** Reported hazard ratios for key temporal/engagement features, backing the importance of volume, recency, and gap-based signals.
- **Cohort trajectories:** Provided stakeholder-friendly dropout timelines (1 − S(t)), highlighting the early risk window (weeks 1–3) that informed our proposed intervention timing and contextualized the supervised/meta-learning results.

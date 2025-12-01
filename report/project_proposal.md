# CS8903 Project Proposal

**Tyler, Alan**, **Dustin**, **Rani Fall 2025**

## Proposal

Below is an overview of the work to be completed for the Fall 2025 GTEDM CS8903 cohort. The following outline represents a proposed scope of work for the course and is subject to change. It serves as an agreement between the student group and lab staff regarding anticipated goals and contributions during the term.

---

## 1\. Introduction & Motivation

Student engagement in online learning environments is a critical predictor of academic success and retention. However, engagement is not a static trait; it fluctuates based on the difficulty of the content, student motivation, and cognitive load. While clickstream data (e.g., pauses, rewinds, and playback speed) offers a rich, non-intrusive source for monitoring engagement, current predictive models often employ a "one-size-fits-all" approach. These static models, whether individual classifiers or ensembles, may fail to adapt to the dynamic nature of a student's learning journey.

This project hypothesizes that a dynamic, adaptive approach to model selection can provide more accurate and timely predictions of student engagement than a single, static model. By treating the selection of the best predictive model as a sequential decision-making problem, we can potentially improve the robustness and accuracy of engagement detection systems. This leads us to our central research questions.

## 2\. Research Questions (RQs)

This research aims to answer the following questions:

* **RQ1:** How do standard supervised learning models (e.g., logistic regression, gradient boosting, RNNs) and static ensembles compare in their ability to predict student engagement from clickstream data?  
* **RQ2:** Can a meta-learning agent, specifically a Deep Q-Network (DQN), learn a policy to dynamically select the optimal predictive model for a given student state, thereby outperforming the best static ensemble?  
* **RQ3:** Under what conditions (e.g., specific sequences of student behavior) does a dynamic model selection approach offer the most significant performance gains over a static approach?

### 

## 3\. Proposed Methodology & Work Plan

To answer these questions, we propose a four-task methodology. This plan is designed to be iterative, allowing insights from the literature review and initial experiments to inform subsequent steps, as suggested by lab feedback.

---

### Task 1: Literature Review and Data Foundation (10 points)

 *Objective: To ground our research in existing work and build a robust data pipeline informed by established feature engineering practices.*

This foundational task directly addresses the feedback on establishing "Steps 1 & 2" of research.

* **1a. Literature Review (5 points):** Conduct a systematic review of the literature on:  
  * Predicting student engagement from clickstream data.  
  * Feature engineering techniques for educational data mining (EDM).  
  * Applications of reinforcement learning and meta-learning in adaptive educational systems.  
  * This review will inform our choice of baseline models, feature construction, and the formulation of our MDP (Task 3).  
* **1b. Data Pipeline & Feature Engineering (5 points):** Based on insights from the literature review, we will collect and process educational clickstream datasets.  
  * **MVP:** Extract core features identified as significant in prior work (e.g., pause/rewind counts, playback speed).  
  * Implement feature windowing to capture both short-term and long-term behavioral signals.  
  * Package the pipeline into a reusable module for the team.

*Success Criteria:* A summary of relevant literature with identified research gaps. A documented, functional data pipeline and feature store available to all team members.

---

### Task 2: Baseline Modeling and Evaluation (10 points)

*Objective: To establish strong supervised baselines to rigorously answer RQ1 and serve as a benchmark for our dynamic approach.*

* **MVP (4 points):** Train and evaluate at least three diverse supervised models (e.g., logistic regression, gradient boosting, RNN/LSTM) using standard metrics (e.g., AUC, F1-score, RMSE).  
* **3 points:** Develop static ensemble models (e.g., weighted averaging, stacking) to create a state-of-the-art static baseline.  
* **3 points:** Perform a comparative analysis to determine the single best model and the best static ensemble, providing an answer to **RQ1**.

*Success Criteria:* A comprehensive report on baseline and ensemble model performance, demonstrating that the ensemble provides a measurable improvement over the best individual model.

---

### Task 3: DQN Meta-Learner for Dynamic Model Selection (10 points) 

*Objective: To develop and evaluate a DQN agent for dynamic model selection to answer RQ2 and RQ3.*

* **MVP (4 points):** Formulate the problem as a Markov Decision Process (MDP):  
  * **State:** A vector representing the student's recent feature window.  
  * **Action:** The selection of a specific predictive model from the pool trained in Task 2\.  
  * **Reward:** The immediate predictive accuracy gain (or a similar metric) compared to a baseline, rewarding the agent for choosing the "correct" model for the current state.  
* **3 points:** Implement and train a DQN agent using an offline dataset, incorporating standard techniques like a replay buffer and a target network for stability.  
* **3 points:** Evaluate the trained DQN policy against the best static ensemble from Task 2\. This will involve analyzing cumulative rewards and overall predictive performance to answer **RQ2**, and analyzing which states lead to superior performance to begin answering **RQ3**.

*Stretch Option (2 points):* Investigate offline RL algorithms (e.g., CQL, IQL) to better handle training on a fixed, pre-existing dataset and mitigate distributional shift issues.

*Success Criteria:* The DQN meta-learner demonstrates a statistically significant improvement in a key performance metric (e.g., cumulative reward, overall predictive accuracy) compared to the static ensemble baseline.

---

### Task 4: Analysis, Synthesis, and Publication (10 points)

*Objective: To synthesize our findings and produce a conference-ready research paper.*

* **5 points:** Write the Introduction, Literature Review/Background, and Methodology sections. The literature review from Task 1 forms the core of the background section.  
* **5 points:** Complete the Results, Discussion, and Conclusion sections. This includes a deeper analysis of the DQN's policy to address **RQ3**, interpreting *why* and *when* it outperforms the static approach. The paper will be tailored for a target conference.

*Success Criteria:* A complete workshop or work-in-progress (WIP) paper draft suitable for submission to a relevant conference (e.g., E@S, AIED, KDD).

---

## 4\. Workstream Assignments & Phased Approach

Our workflow is designed to be iterative, allowing early-phase findings to shape later work.

* **Phase 1 (Weeks 1-4):** Primarily focused on **Task 1 (Literature Review & Data)**. The literature review will be a top priority to ensure our methodology is well-founded. Concurrently, we will begin preliminary experiments for **Task 2**.  
* **Phase 2 (Weeks 5-9):** Focus shifts to completing **Task 2 (Baselines)** to answer RQ1 and beginning the core development of **Task 3 (DQN Meta-Learner)**. The writing process (**Task 4**) begins with the Introduction and Methods sections.  
* **Phase 3 (Weeks 10-14):** Intensive work on **Task 3** to train and evaluate the DQN, answering RQ2 and RQ3. The final writing and analysis for **Task 4** will be completed.

## 5\. Challenges

* **Reward Definition:** Defining an appropriate reward signal that accurately reflects model performance without introducing bias.  
* **Offline RL Stability:** Ensuring the DQN can be trained effectively and stably from a static log of historical data.  
* **Evaluation:** Designing a robust evaluation protocol that fairly compares the dynamic agent against the static baseline.  
  ---

## Grading Breakdown	

* **Task 1: Data & Features** – 10 points  
* **Task 2: Baselines & Ensemble** – 10 points  
* **Task 3: DQN Meta-Learner** – 10 points  
* **Task 4: Write Paper** \- 10 points

**Total \= 40 possible points** (Goal is ≥20 for MVP).

---

## Deliverables

* Shared dataset \+ feature extraction pipeline.  
* Baseline benchmark report with ensemble results.  
* DQN meta-learner code \+ evaluation curves.  
* Final report (group-authored, non-negotiable).

# 
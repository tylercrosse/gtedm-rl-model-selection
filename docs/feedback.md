Here are a few options for the prompt, depending on what kind of feedback you
need most right now. You can paste these into an LLM (like Claude 3, GPT-4, or
back into Gemini) along with the text of your paper.

### Option 1: The "Ruthless Reviewer" (Best for finding logic holes)

_Use this if you want to know if your argument for the "negative result" holds
water and if a conference reviewer would accept it._

```markdown
**System/Persona:** Act as a strict senior reviewer for a top-tier conference
like **LAK (Learning Analytics and Knowledge)** or **EDM (Educational Data
Mining)**. You prefer rigorous empirical analysis over fancy modeling.

**Context:** I am a graduate student submitting a paper on "Dynamic Model
Selection for Student Dropout Prediction." **The Pivot:** This is a "negative
result" paper. Our proposed Offline RL (DQN) model did _not_ outperform the
static baseline (Random Forest). Instead of hiding this, we are pivoting the
paper to focus on a **"Diagnostic Cascade"** that explains _why_ it failed
(specifically: state representation inadequacy, feature redundancy, and
distributional shift).

**Task:** Review the attached draft and evaluate the following:

1. **The Narrative Pivot:** Does the paper successfully frame the "failure" as a
   scientific contribution? Does it sound objective, or does it sound like I am
   making excuses for a bad model?
2. **The "Oracle Gap" Argument:** Is the concept of the "Oracle Gap" (the
   theoretical headroom) explained clearly enough to justify why we attempted
   meta-learning in the first place?
3. **Evidence Strength:** Is the evidence in the "Diagnostic Cascade" (formerly
   Appendix C) strong enough to support the claim that the problem is currently
   "unlearnable" with standard features?
4. **Red Flags:** Point out any claims that are not supported by the data or any
   sections that feel "defensive."

**Output:** Please provide a "Strengths & Weaknesses" list and a "Verdict"
(Accept, Weak Accept, Reject) based on the current state of the draft.
```

---

### Option 2: The "Narrative Architect" (Best for restructuring)

_Use this if you are struggling with moving Appendix C into the main body and
want help with the flow._

```markdown
**System/Persona:** Act as an expert academic editor and research supervisor.

**Context:** I have a draft paper where the most interesting findings (a
diagnostic analysis of why our model failed) were buried in **Appendix C**. I
need to move these findings into the **Results** and **Discussion** sections of
the main body.

**Task:** Read the attached text (which includes the old Appendix C) and provide
a restructuring plan.

1. **Restructuring:** Specifically, tell me which paragraphs from the Appendix
   should be moved to which section (Results vs. Discussion).
2. **Abstract Rewrite:** Based on the text, draft a new abstract that highlights
   the "Diagnostic Cascade" and the "39.1% consistency ceiling" as the main
   contributions.
3. **Introduction Hook:** Suggest a new opening paragraph for the Introduction
   that "spoils the ending"—telling the reader immediately that this paper
   explores the limits of Offline RL for this specific task.

**Tone:** Constructive, collaborative, and focused on storytelling.
```

---

### Option 3: The "Sanity Check" (Quickest feedback)

_Use this if you just want to make sure you aren't missing anything obvious._

```markdown
**Task:** I am writing a research paper about using Deep Q-Networks (DQN) for
student dropout prediction. **Key Finding:** My DQN achieved 0.760 accuracy,
while the baseline Random Forest achieved 0.770. **My Argument:** I argue that
this negative result is valuable because I discovered a "State Representation
Bottleneck" (features were redundant with probabilities, and state-action
consistency was only 39%).

**Question:** Based on the attached draft:

1. Is this argument convincing?
2. Do I clearly explain _why_ the DQN failed, or is it confusing?
3. What is the single weakest section of this paper that needs the most work?
```

---

**Tip for using these:** Since your paper relies heavily on specific terms like
**"Oracle Gap," "Risk Bins,"** and **"Diagnostic Cascade,"** make sure the LLM
has definitions of these if they aren't fully clear in the text yet. However,
based on your draft, these seem well-defined. Option 1 is likely your best bet
for a rigorous check before final submission.

# Figure Sizing Migration Plan

## Overview

This plan describes how to migrate all figure-generating code in the project to use
the centralized `figure_utils.py` module for consistent sizing and fonts.

**Goal:** All figures render at intended size with readable fonts in the final PDF.

**Current state:** 17 files define their own FIGSIZE/RCPARAMS constants, leading to inconsistencies.

**Target state:** Single source of truth in `utils/figure_utils.py`, imported everywhere.

---

## Phase 1: Setup Central Module

### 1.1 Move `figure_utils.py` to `utils/`

```bash
# Move from test location to permanent home
mv report/figure_test/figure_utils.py utils/figure_utils.py
```

### 1.2 Verify the module works from new location

```python
# Test import from any notebook
import sys
sys.path.insert(0, '../../utils')  # adjust as needed
from figure_utils import set_size, RCPARAMS
```

### 1.3 Add `__init__.py` to utils if needed

```python
# utils/__init__.py
from .figure_utils import set_size, RCPARAMS, ASPECT_RATIOS
```

---

## Phase 2: Update Exploration Notebooks (8 files)

**Location:** `research/notebooks/exploration/`

These files already have the most consistent patterns. Update in this order:

| # | File | Current Constants | Priority |
|---|------|-------------------|----------|
| 1 | `course_data_analysis.py` | FIGSIZE_1COL, FIGSIZE_2COL, RCPARAMS_1COL, RCPARAMS_2COL | HIGH |
| 2 | `learner_trajectories.py` | Same as above | HIGH |
| 3 | `sawtooth_analysis.py` | FIGSIZE_2COL, RCPARAMS_2COL | MEDIUM |
| 4 | `spike_timing_analysis.py` | FIGSIZE_2COL, RCPARAMS_2COL | MEDIUM |
| 5 | `proctored_exam_comparison.py` | FIGSIZE_2COL, RCPARAMS_2COL | MEDIUM |
| 6 | `online_exam_analysis.py` | FIGSIZE_2COL, RCPARAMS_2COL | MEDIUM |
| 7 | `content_density_comparison.py` | FIGSIZE_2COL, RCPARAMS_2COL | MEDIUM |
| 8 | `data_exploration.py` | Mixed (Plotly + matplotlib) | LOW |

### Migration template for each file:

**Before:**
```python
import matplotlib.pyplot as plt
import seaborn as sns

# Figure size constants
FIGSIZE_1COL = (3.3, 2.5)
FIGSIZE_2COL = (7.0, 3.5)

RCPARAMS_2COL = {
    "font.size": 12,
    "axes.titlesize": 14,
    ...
}

plt.style.use("ggplot")
sns.set_palette("husl")
plt.rcParams.update(RCPARAMS_2COL)

fig, ax = plt.subplots(figsize=FIGSIZE_2COL)
```

**After:**
```python
import matplotlib.pyplot as plt
import seaborn as sns
import sys
sys.path.insert(0, "../../../utils")
from figure_utils import set_size, RCPARAMS

plt.style.use("ggplot")
sns.set_palette("husl")
plt.rcParams.update(RCPARAMS["full"])  # or "column" for single-column

fig, ax = plt.subplots(figsize=set_size("full"))  # or "column"
```

---

## Phase 3: Update Model Visualization Files (7 files)

**Location:** `research/models/engagement_prediction/`

These files have more varied patterns. Update carefully:

| # | File | Current figsize | Notes |
|---|------|-----------------|-------|
| 1 | `meta_ablation_analysis.py` | (7.0, 2.5), (7.0, 5.0) | Already uses RCPARAMS_2COL |
| 2 | `visualize_meta_policies.py` | (8, 5), (10, 6), (8, 6) | Custom MODEL_COLORS |
| 3 | `visualize_dropout.py` | (12, 6), (14, 8), (12, 10) | sns.set_theme style |
| 4 | `analyze_dropout.py` | (10, 8), (10, 6), (8, 8) | dpi=150 |
| 5 | `meta_window_ablation_v2_nb.py` | (18, 5) | Wide multi-panel |
| 6 | `meta_window_ablation_v2.py` | (18, 5) | Same as above |
| 7 | `window_length_ablation.py` | (14, 12) | 4-subplot grid |

### Special considerations:

1. **Wide multi-panel figures** (18, 5): Use `set_size("full", subplots=(1, 3))` or custom aspect
2. **Very tall figures** (14, 12): Use `set_size("full", aspect=0.85, subplots=(2, 2))`
3. **Preserve MODEL_COLORS**: Keep custom color definitions, only replace sizing

---

## Phase 4: Update Survival Analysis (1 file)

**Location:** `research/notebooks/survival_analysis/`

| File | Current figsize | Notes |
|------|-----------------|-------|
| `survival_analysis.py` | (12, 7), (10, 6), (14, 10) | Lifelines integration |

This file uses larger figures for detailed survival curves. May need custom aspect ratios.

---

## Phase 5: Update CLAUDE.md

Replace the current visualization standards section with:

```markdown
### Figure Sizing

Use the centralized `figure_utils.py` module for all figures:

```python
from utils.figure_utils import set_size, RCPARAMS

# Single-column figure
plt.rcParams.update(RCPARAMS['column'])
fig, ax = plt.subplots(figsize=set_size('column'))

# Full-width figure
plt.rcParams.update(RCPARAMS['text'])
fig, ax = plt.subplots(figsize=set_size('text'))

# Full-width with subplots
fig, axes = plt.subplots(2, 2, figsize=set_size('text', subplots=(2, 2)))

# Square heatmap
fig, ax = plt.subplots(figsize=set_size('column', aspect='square'))
```

**Available configurations:**
- `'text'` / `'full'`: Full-width figures (`figure*` environment)
- `'column'`: Single-column figures (`figure` environment)
- `'half'`: Half-column subfigures (use with `fraction=0.48`)
- `'third'`: Third-column subfigures (use with `fraction=0.32`)

**Aspect ratios:**
- `'golden'`: Default (≈0.618)
- `'square'`: 1.0 (heatmaps, confusion matrices)
- `'wide'`: 0.5 (timelines)
- `'tall'`: 1.2 (plots with legends below)
```

---

## Phase 6: Regenerate All Figures

After updating all files:

```bash
# Run each notebook/script to regenerate figures
cd research/notebooks/exploration
for f in *.py; do uv run python "$f"; done

cd ../../models/engagement_prediction
for f in *.py; do uv run python "$f"; done

cd ../../notebooks/survival_analysis
uv run python survival_analysis.py
```

---

## Phase 7: Verify in LaTeX

1. Recompile `report/main.tex`
2. Check each figure for:
   - [ ] Readable axis labels (≥8pt in final PDF)
   - [ ] Readable legend text
   - [ ] No clipping or overflow
   - [ ] Consistent appearance across figures

---

## Checklist

### Phase 1: Setup
- [ ] Move `figure_utils.py` to `utils/`
- [ ] Test import from different locations
- [ ] Add to `utils/__init__.py`

### Phase 2: Exploration notebooks
- [ ] course_data_analysis.py
- [ ] learner_trajectories.py
- [ ] sawtooth_analysis.py
- [ ] spike_timing_analysis.py
- [ ] proctored_exam_comparison.py
- [ ] online_exam_analysis.py
- [ ] content_density_comparison.py
- [ ] data_exploration.py (Plotly files - may skip)

### Phase 3: Model visualizations
- [ ] meta_ablation_analysis.py
- [ ] visualize_meta_policies.py
- [ ] visualize_dropout.py
- [ ] analyze_dropout.py
- [ ] meta_window_ablation_v2_nb.py
- [ ] meta_window_ablation_v2.py
- [ ] window_length_ablation.py

### Phase 4: Survival analysis
- [ ] survival_analysis.py

### Phase 5: Documentation
- [ ] Update CLAUDE.md visualization section
- [ ] Remove old FIGSIZE/RCPARAMS guidance

### Phase 6: Verification
- [ ] Regenerate all figures
- [ ] Recompile LaTeX
- [ ] Visual inspection of PDF

---

## Rollback Plan

If issues arise:
1. Git stash/revert changes to individual files
2. Keep backup of original `figure_utils.py` settings
3. Test figures one file at a time before bulk updates

---

## Notes

- **Don't update Jupyter notebooks (.ipynb)** directly - update the `.py` equivalents
- **Plotly files** (data_exploration.py) can be skipped or handled separately
- **Custom colors** (MODE_PALETTE, MODEL_COLORS) should be preserved
- **Output paths** should remain unchanged (`report/figures/`)

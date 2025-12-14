# CS8903: Dynamic Model Selection for Student Engagement Prediction

**Team: Tyler, Alan, Dustin, Rani** | **Fall 2025** | **Georgia Tech Educational Data Mining Lab**

## Overview

This project investigates dynamic model selection for predicting student engagement from clickstream data in online learning environments. We hypothesize that a meta-learning agent (Deep Q-Network) can learn to dynamically select optimal predictive models based on student state, outperforming static approaches.

## Research Questions

**RQ1:** How do standard supervised learning models and static ensembles compare in predicting student engagement from clickstream data?

**RQ2:** Can a DQN meta-learner dynamically select optimal models and outperform the best static ensemble?

**RQ3:** Under what conditions does dynamic model selection offer the most significant performance gains?

## Methodology

### Task 1: Literature Review and Data Foundation

- Systematic review of student engagement prediction and feature engineering
- Development of reusable data pipeline and feature extraction module
- Feature windowing for temporal behavioral patterns

### Task 2: Baseline Modeling and Evaluation

- Train diverse supervised models (logistic regression, gradient boosting, RNN/LSTM)
- Develop static ensemble approaches (weighted averaging, stacking)
- Comparative analysis to establish performance benchmarks

### Task 3: DQN Meta-Learner for Dynamic Model Selection

- Formulate problem as Markov Decision Process
- Implement and train DQN agent with replay buffer and target network
- Evaluate against static baselines and analyze policy decisions

### Task 4: Analysis, Synthesis, and Publication

- Comprehensive analysis addressing all research questions
- Conference-ready research paper with empirical results
- Investigation of when and why dynamic selection outperforms static approaches

## Project Structure

```text
├── research/                    # Core research modules and notebooks
│   ├── models/                  # Model implementations
│   │   ├── course_completion/   # Course completion prediction models
│   │   ├── engagement_prediction/  # Student engagement prediction (primary focus)
│   │   └── grade_prediction/    # Grade prediction models
│   ├── notebooks/               # Jupyter notebooks for analysis
│   │   ├── exploration/         # Data exploration
│   │   ├── experiments/         # Experimental analysis
│   │   └── examples/            # Usage examples
│   ├── data/                    # Data processing utilities
│   ├── docs/                    # Detailed research documentation
│   └── infrastructure/          # ClickHouse and database setup
├── data/                        # Clickstream datasets (organized by year/month)
├── utils/                       # Shared utility functions
│   └── figure_utils.py          # Publication-quality figure utilities
├── results/                     # Experiment outputs, models, and metrics
├── plots/                       # Generated visualizations (HTML, interactive)
├── report/                      # LaTeX paper and publication figures
│   ├── main.tex                 # Main paper file (EDM article class)
│   ├── figures/                 # Publication-ready figures (PDF + PNG)
│   └── sigproc.bib              # Bibliography
└── pyproject.toml               # Project dependencies and configuration
```

For detailed workflows and best practices, see the [Research Guide](./research/docs/RESEARCH_GUIDE.md).

## Getting Started

### Prerequisites

- **Python 3.10+** (Python 3.14 recommended)
- **[uv](https://github.com/astral-sh/uv)** - Fast Python package manager
- **Docker and Docker Compose** (optional, for ClickHouse database)
- Access to Georgia Tech's EdX clickstream datasets

### Quick Setup

1. **Clone the repository**

   ```bash
   git clone <repository-url>
   cd edx-research-base
   ```

2. **Install dependencies with uv**

   ```bash
   uv sync
   ```

3. **Start working**

   ```bash
   # Run Python scripts
   uv run python -m research.models.engagement_prediction.train

   # Launch Jupyter Lab
   uv run jupyter lab

   # Compile the paper
   cd report && latexmk -pdf main.tex
   ```

4. **(Optional) Start ClickHouse for large-scale queries**

   ```bash
   docker-compose up -d
   ```

For detailed workflows, experiment setup, and best practices, see the [Research Guide](./research/docs/RESEARCH_GUIDE.md).

### Important Documentation

- **[Background of Concepts](./docs/background.md)** - The main techniques / concepts that people might need background on
- **[Research Guide](./research/docs/RESEARCH_GUIDE.md)** - Detailed workflows for running experiments and creating visualizations

## Data

The project uses clickstream data from Georgia Tech's EdX courses, containing:

- Video interaction events (play, pause, speed changes, seeking)
- Problem-solving events
- Forum participation
- Navigation patterns
- Temporal features and session information

**Note:** All personally identifiable information (PII) has been removed from the datasets.

## Key Features

- **Dynamic Model Selection**: DQN agent learns to choose optimal models based on student state
- **Temporal Feature Engineering**: Window-based feature extraction for behavioral patterns
- **Comprehensive Evaluation**: Multiple metrics and statistical significance testing
- **Reproducible Research**: Containerized environment and detailed documentation

## Project Status & Deliverables

### Completed

- ✅ Literature review and research gap analysis
- ✅ Data pipeline and feature extraction module
- ✅ Baseline supervised learning models (Random Forest, XGBoost, LSTM)
- ✅ Static ensemble implementations
- ✅ Temporal modeling with multiple observation/prediction windows
- ✅ Comprehensive ablation studies and visualizations

### In Progress

- 🔄 DQN meta-learner for dynamic model selection
- 🔄 Conference paper (Methods complete, Results in progress)

### Planned

- 📋 Cross-validation experiments
- 📋 Final paper submission and presentation

## About the Data Pipeline

The data processing pipeline handles:

- Event filtering and normalization
- Feature extraction from raw clickstream events
- Temporal windowing for behavioral pattern capture
- Data validation and quality checks

For detailed information about the clickstream data structure and processing, see the [ClickHouse documentation](./research/infrastructure/clickhouse/README_CLICKHOUSE.md).

## Working with Visualizations and the Paper

### Creating Publication-Quality Figures

The project uses standardized figure utilities to ensure consistent, publication-ready visualizations:

```python
from utils.figure_utils import set_size, RCPARAMS
import matplotlib.pyplot as plt

# Set up for single-column figure
plt.style.use("ggplot")
plt.rcParams.update(RCPARAMS["column"])
fig, ax = plt.subplots(figsize=set_size("column"))

# Your plotting code here...

# Save both PDF and PNG
fig.savefig("report/figures/my_figure.pdf", bbox_inches="tight")
fig.savefig("report/figures/my_figure.png", dpi=300, bbox_inches="tight")
```

### Compiling the Paper

```bash
cd report
latexmk -pdf main.tex    # Build PDF
latexmk -c               # Clean auxiliary files
```

The paper uses the EDM article class (two-column format). Figures should follow sizing conventions in `utils/figure_utils.py`.

## Contributing

This is a research project for CS8903. The codebase follows standard research practices with:

- Modular, reusable components
- Comprehensive documentation
- Version-controlled experiments
- Reproducible results
- Standardized visualization workflows
- Publication-quality output standards

---

*This project is part of the Georgia Tech Educational Data Mining Lab's research on adaptive learning systems and student engagement prediction.*

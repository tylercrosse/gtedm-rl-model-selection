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

```
├── research/                 # Core research modules and notebooks
│   ├── models/              # Model implementations
│   │   ├── course_completion/   # Course completion prediction models
│   │   └── grade_prediction/    # Grade prediction models
│   ├── notebooks/           # Jupyter notebooks for analysis
│   ├── data/               # Data processing utilities
│   └── results/            # Experimental results and outputs
├── data/                   # Clickstream datasets (organized by year/month)
├── utils/                  # Utility functions for data processing
└── docker-compose.yml      # Containerized environment setup
```

## Getting Started

### Prerequisites
- Docker and Docker Compose
- Python 3.8+
- Access to Georgia Tech's EdX clickstream datasets

### Setup
1. Clone the repository
2. Set up the environment:
   ```bash
   docker-compose up -d
   ```
3. Follow the [Research Guide](./research/docs/RESEARCH_GUIDE.md) for detailed setup instructions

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

## Deliverables

- ✅ Literature review and research gap analysis
- ✅ Data pipeline and feature extraction module
- ✅ Baseline supervised learning models
- ✅ Static ensemble implementations
- 🔄 DQN meta-learner for dynamic model selection
- 📋 Conference-ready research paper

## About the Data Pipeline

The data processing pipeline handles:
- Event filtering and normalization
- Feature extraction from raw clickstream events
- Temporal windowing for behavioral pattern capture
- Data validation and quality checks

For detailed information about the clickstream data structure and processing, see the [ClickHouse documentation](./research/infrastructure/clickhouse/README_CLICKHOUSE.md).

## Contributing

This is a research project for CS8903. The codebase follows standard research practices with:
- Modular, reusable components
- Comprehensive documentation
- Version-controlled experiments
- Reproducible results

---

*This project is part of the Georgia Tech Educational Data Mining Lab's research on adaptive learning systems and student engagement prediction.*
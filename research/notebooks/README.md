# Research Notebooks

This directory contains Jupyter notebooks organized by research phase and purpose.

## Directory Structure

```
notebooks/
├── exploration/           # Initial data exploration and analysis
│   ├── data_exploration.py
│   ├── outcome_exploration.py
│   └── simple_outcome_check.py
├── experiments/           # Experimental analysis and model development
│   └── duckdb_sandbox.ipynb
├── examples/             # Example notebooks showing usage patterns
│   └── query_downloaded_table.ipynb
└── reports/              # Generated reports, visualizations, and results
    └── figures/          # Output files (HTML, CSV, PNG)
```

## Getting Started

1. **Set up the environment:**
   ```bash
   cd research/
   python scripts/setup_environment.py
   ```

2. **Start Jupyter:**
   ```bash
   jupyter lab
   ```

3. **Open notebooks from the appropriate directory:**
   - Start with `exploration/` for understanding the data
   - Use `experiments/` for developing new analyses
   - Reference `examples/` for usage patterns

## Notebook Categories

### Exploration Notebooks (`exploration/`)
- **data_exploration.py**: Initial data analysis and visualization
- **outcome_exploration.py**: Analysis of course completion patterns
- **simple_outcome_check.py**: Quick checks for data quality

### Experiment Notebooks (`experiments/`)
- **duckdb_sandbox.ipynb**: Interactive data exploration with DuckDB

### Example Notebooks (`examples/`)
- **query_downloaded_table.ipynb**: Demonstrates data querying patterns

### Report Outputs (`reports/figures/`)
Contains generated visualizations, data files, and model outputs from research activities.

## Best Practices

1. **Keep notebooks focused**: Each notebook should have a clear, single purpose
2. **Document your process**: Add markdown cells explaining your methodology
3. **Version control outputs**: Commit important results but not temporary files
4. **Reproducible research**: Set random seeds and document parameters
5. **Clean up outputs**: Remove large temporary files before committing

## Template Structure

When creating new notebooks, follow this structure:

```python
# %%
"""
Title: Brief description of the notebook's purpose

Objectives:
- What you aim to accomplish
- Key questions to answer

Methodology:
- Data sources
- Analysis approach
- Key assumptions
"""

# %%
# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# %%
# Load and prepare data
# (Your data loading code here)

# %%
# Analysis and visualization
# (Your analysis code here)

# %%
# Results and conclusions
# (Your summary and findings here)
```

## Data Sources

Notebooks in this project typically work with:
- **ClickHouse**: High-performance analytics database
- **DuckDB**: Local analytical queries
- **Parquet files**: Raw event data in the `data/silver/events_v2/` directory

## Troubleshooting

- **Memory issues**: Use `USING SAMPLE` clauses for large datasets
- **Connection issues**: Check ClickHouse/DuckDB configuration
- **Import errors**: Ensure all dependencies are installed via `research/requirements.txt`

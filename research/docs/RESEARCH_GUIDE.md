# EdX Research Framework Guide

A comprehensive guide for conducting research with the EdX analytics framework.

**For high-level project overview, see [README.md](../../README.md)**
**For background on the concepts covered see [background.md](../../docs/background.md)**

## 🚀 Quick Start

### 1. Environment Setup

From the project root directory:

```bash
# Install all dependencies with uv
uv sync

# Verify installation
uv run python -c "import pandas, numpy, sklearn, torch; print('✅ All dependencies installed')"
```

### 2. Start Jupyter Lab

```bash
# From project root
uv run jupyter lab
```

Navigate to the `research/notebooks/` directory and start exploring!

### 3. Optional: Set up ClickHouse for Large-Scale Queries

```bash
# Start ClickHouse database
docker-compose up -d

# Check status
docker-compose ps
```

## 📁 Project Structure

```text
research/
├── docs/                      # Documentation
│   └── RESEARCH_GUIDE.md      # This guide
├── models/                    # Machine learning models
│   ├── course_completion/     # Course completion prediction
│   ├── engagement_prediction/ # Student engagement prediction (primary)
│   └── grade_prediction/      # Grade prediction
├── notebooks/                 # Jupyter notebooks & scripts
│   ├── exploration/           # Data exploration scripts
│   ├── experiments/           # Experimental analysis
│   └── examples/              # Usage examples
├── data/                      # Data processing utilities
└── infrastructure/            # Infrastructure setup
    └── clickhouse/            # ClickHouse configuration
```

See [README.md](../../README.md) for the complete project structure including `report/`, `utils/`, and `results/` directories.

## 📊 Running Experiments

### Running Model Training Scripts

The primary research focus is on student engagement prediction. Run experiments using `uv`:

```bash
# From project root

# Train engagement prediction models
uv run python -m research.models.engagement_prediction.train_baselines

# Run specific model type
uv run python -m research.models.engagement_prediction.train_lstm

# Train course completion models
uv run python -m research.models.course_completion.train
```

### Using Models in Notebooks

```python
# Import model modules
from research.models.engagement_prediction import baseline_models
from research.models.course_completion.data import data_loader

# Import utilities
from utils.figure_utils import set_size, RCPARAMS

# Your analysis code here...
```

### Experiment Outputs

All experiment results are saved to the `results/` directory at the project root:

```text
results/
├── engagement_prediction/
│   ├── models/              # Saved model checkpoints
│   ├── metrics/             # Performance metrics
│   └── predictions/         # Model predictions
├── ablation_studies/        # Window configuration studies
└── plots/                   # Exploratory visualizations
```

## 🔍 Data Exploration

### Using DuckDB for Local Analysis

```python
import duckdb
from pathlib import Path

# Connect to data
con = duckdb.connect()
data_path = Path("../../data/silver/events_v2")

# Query with sampling for exploration
df = con.execute(f"""
    SELECT *
    FROM delta_scan('{data_path}')
    USING SAMPLE 0.01% (reservoir)
    LIMIT 5000
""").df()
```

### Using ClickHouse for Performance

```python
import clickhouse_connect

# Connect to ClickHouse
client = clickhouse_connect.get_client(
    host="localhost",
    port=8123,
    username="default",
    password="your_password"
)

# Query large datasets efficiently
df = client.query_df("""
    SELECT
        user_id,
        course_id,
        event_type,
        COUNT(*) as event_count
    FROM edx_analytics.events
    WHERE event_time >= '2023-01-01'
    GROUP BY user_id, course_id, event_type
    ORDER BY event_count DESC
    LIMIT 1000
""")
```

## 📊 Creating Publication-Quality Visualizations

### Standard Workflow


1. **Import the utilities:**

   ```python
   from utils.figure_utils import set_size, RCPARAMS
   import matplotlib.pyplot as plt
   import seaborn as sns
   ```

2. **Set up your figure:**

   ```python
   # Use ggplot style
   plt.style.use("ggplot")

   # Single-column figure (most common)
   plt.rcParams.update(RCPARAMS["column"])
   fig, ax = plt.subplots(figsize=set_size("column"))

   # Full-width figure (for wide plots or multi-panel)
   plt.rcParams.update(RCPARAMS["full"])
   fig, ax = plt.subplots(figsize=set_size("full"))
   ```

3. **Create your plot:**

   ```python
   # Your plotting code
   ax.plot(x, y, label="Model A")
   ax.set_xlabel("Feature Window (days)")
   ax.set_ylabel("F1 Score")
   ax.legend()
   ```

4. **Save both formats:**

   ```python
   # ALWAYS save both PDF (for LaTeX) and PNG (for presentations)
   fig.savefig("report/figures/my_figure.pdf", bbox_inches="tight")
   fig.savefig("report/figures/my_figure.png", dpi=300, bbox_inches="tight")
   plt.close()
   ```

### Figure Types and Sizing

| Use Case | Configuration | LaTeX Environment |
|----------|---------------|-------------------|
| Standard plot | `set_size("column")` | `\begin{figure}` with `\columnwidth` |
| Wide plot/multi-panel | `set_size("full")` | `\begin{figure*}` with `\textwidth` |
| Two side-by-side | `set_size("column", fraction=0.48)` | Subfigures at `0.48\columnwidth` |
| Square heatmap | `set_size("column", aspect="square")` | `\begin{figure}` with `\columnwidth` |

### Exploratory vs. Publication Plots

**Exploratory plots** (save to `plots/` or `results/plots/`):

- Can use any format (HTML for interactive Plotly charts)
- No strict size requirements
- Focus on insight discovery

**Publication plots** (save to `report/figures/`):

- MUST use `figure_utils.py` for sizing
- MUST save both PDF and PNG
- MUST follow naming convention: `figN_description.{pdf,png}`
- Use ggplot style for consistency

## 📝 Working with the Paper

### Compiling the LaTeX Paper

```bash
# From project root
cd report

# Build the PDF
latexmk -pdf main.tex

# Clean auxiliary files
latexmk -c

# Full clean (including PDF)
latexmk -C
```

### Adding Figures to the Paper

1. **Create figure using standards above** and save to `report/figures/`
2. **Add to LaTeX:**

   ```latex
   % Single-column figure
   \begin{figure}[t]
   \centering
   \includegraphics[width=\columnwidth]{figures/my_figure.pdf}
   \caption{Your caption here}
   \label{fig:my_figure}
   \end{figure}

   % Full-width figure (spans both columns)
   \begin{figure*}[t]
   \centering
   \includegraphics[width=\textwidth]{figures/wide_figure.pdf}
   \caption{Your wide figure caption}
   \label{fig:wide_figure}
   \end{figure*}
   ```

3. **Reference in text:** `See Figure~\ref{fig:my_figure}...`

## 🚀 Best Practices

### 1. Reproducible Research

- Set random seeds: `random_state=42`
- Document all parameters and configuration
- Use version control for code and results
- Save metadata with all outputs

### 2. Performance Optimization

- Use sampling for initial exploration: `USING SAMPLE 0.01%`
- Leverage ClickHouse for large-scale queries
- Process data in batches when possible
- Monitor memory usage with large datasets

### 3. Code Organization

- Keep notebooks focused on single analyses
- Use modular functions for reusable code
- Follow the established directory structure
- Document your methodology in markdown cells

### 4. Visualization Standards

- **ALWAYS** use `utils/figure_utils.py` for publication figures
- **ALWAYS** save both PDF and PNG versions
- Follow consistent color palette (ggplot style)
- Check figure readability at publication scale

## 🔧 Troubleshooting

### Common Issues

#### 1. Dependency Issues

```bash
# Reinstall all dependencies
uv sync --reinstall

# Verify Python version (requires 3.10+)
python --version

# Check if uv is installed
uv --version
```

#### 2. ClickHouse Connection Issues

```bash
# Check ClickHouse status
docker-compose ps

# View logs
docker-compose logs clickhouse

# Restart ClickHouse
docker-compose restart clickhouse
```

#### 3. Import Errors

```bash
# Make sure you're running from project root
pwd  # Should show: .../edx-research-base

# Run with uv to use correct environment
uv run python -m research.models.engagement_prediction.train

# For notebooks, make sure to use uv
uv run jupyter lab
```

#### 4. Figure Size/Font Issues

If figures look wrong in the compiled paper:

```python
# Make sure you're using the utilities correctly
from utils.figure_utils import set_size, RCPARAMS

# Update rcParams BEFORE creating the figure
plt.rcParams.update(RCPARAMS["column"])

# Use set_size for figsize
fig, ax = plt.subplots(figsize=set_size("column"))

# Check that fonts are readable in the PDF
```

#### 5. LaTeX Compilation Errors

```bash
# Clean build artifacts and try again
cd report
latexmk -C
latexmk -pdf main.tex

# Check for missing packages
# Make sure you have a full LaTeX distribution (TeX Live or MacTeX)
```

## 📈 Extending the Framework

### Adding New Models

1. **Create model directory:**

   ```bash
   mkdir -p research/models/your_model_name/
   ```

2. **Implement your model:**

   Create a Python module with your model implementation. Follow the structure in `research/models/engagement_prediction/` as a reference.

3. **Add training script:**

   ```python
   # research/models/your_model_name/train.py

   def train_model(config):
       """Train your model with given configuration."""
       # Your training code
       pass

   if __name__ == "__main__":
       # CLI interface using argparse
       train_model(config)
   ```

4. **Run your model:**

   ```bash
   uv run python -m research.models.your_model_name.train
   ```

### Adding New Analyses

1. **Create a Jupyter notebook:**

   ```bash
   # In research/notebooks/exploration/ or research/notebooks/experiments/
   uv run jupyter lab
   ```

2. **Import utilities:**

   ```python
   # In your notebook
   from utils.figure_utils import set_size, RCPARAMS
   from research.models.engagement_prediction import baseline_models

   # Your analysis code
   ```

3. **Save results:**
   - Exploratory plots → `plots/` or `results/plots/`
   - Publication figures → `report/figures/` (both PDF and PNG)
   - Model outputs → `results/your_analysis_name/`

## 📋 Research Workflow

### 1. 🔍 Exploration Phase

- Use `research/notebooks/exploration/` for initial data analysis
- Understand data structure and patterns
- Identify research questions and hypotheses
- Create exploratory visualizations (save to `plots/`)

### 2. 🧪 Experimentation Phase

- Develop experiments in `research/notebooks/experiments/`
- Test different model architectures and hyperparameters
- Run systematic ablation studies
- Save experiment outputs to `results/`

### 3. 📊 Analysis Phase

- Analyze results across all experiments
- Create publication-quality visualizations using `utils/figure_utils.py`
- Save figures to `report/figures/` (both PDF and PNG)
- Document findings in notebooks

### 4. 📝 Writing Phase

- Add figures to `report/main.tex`
- Write/update paper sections
- Compile with `latexmk -pdf main.tex`
- Iterate based on results

### 5. 📚 Documentation Phase

- Update this guide if you add new workflows
- Share findings with team
- Archive important results with clear naming

## 🤝 Contributing to This Project

When adding new research components:

1. **Follow established patterns**
   - Use `uv run` for all Python commands
   - Follow directory structure conventions

2. **Visualization standards**
   - **ALWAYS** use `utils/figure_utils.py` for publication figures
   - **ALWAYS** save both PDF and PNG
   - Follow ggplot style for consistency

3. **Document your work**
   - Add docstrings to functions
   - Document methodology in notebook markdown cells
   - Update this guide when adding new workflows

4. **Code quality**
   - Use Black formatter (automatic with `uv`)
   - Set random seeds for reproducibility
   - Save experiment configurations with results

## 📚 Additional Resources

- **[README.md](../../README.md)** - Project overview and quick start
- **[ClickHouse Docs](../infrastructure/clickhouse/README_CLICKHOUSE.md)** - Database setup and query patterns
- **[utils/figure_utils.py](../../utils/figure_utils.py)** - Figure sizing utilities source code

## 💡 Quick Referenceƒ

### Common Commands

```bash
# Install/update dependencies
uv sync

# Run model training
uv run python -m research.models.engagement_prediction.train

# Start Jupyter Lab
uv run jupyter lab

# Compile paper
cd report && latexmk -pdf main.tex

# Start/stop ClickHouse
docker-compose up -d
docker-compose down
```

### Directory Quick Reference

| Directory | Purpose |
|-----------|---------|
| `research/models/` | Model implementations |
| `research/notebooks/exploration/` | Data exploration |
| `research/notebooks/experiments/` | Experiment analysis |
| `results/` | Experiment outputs and saved models |
| `plots/` | Exploratory/interactive visualizations |
| `report/figures/` | Publication-ready figures (PDF + PNG) |
| `report/` | LaTeX paper source |
| `utils/` | Shared utilities (especially `figure_utils.py`) |

### File Naming Conventions

- Publication figures: `figN_description.{pdf,png}` in `report/figures/`
- Experiment results: `results/model_type_YYYYMMDD_description/`
- Notebooks: `description.ipynb` in appropriate subdirectory


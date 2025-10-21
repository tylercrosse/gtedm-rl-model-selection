# EdX Research Framework Guide

A comprehensive guide for conducting research with the organized edX analytics framework.

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Navigate to research directory
cd research/

# Set up the research environment
python scripts/setup_environment.py

# Install Jupyter kernel (optional)
python -m ipykernel install --user --name edx-research --display-name "EdX Research"
```

### 2. Start Jupyter Lab

```bash
jupyter lab
```

Navigate to the `research/notebooks/` directory and start exploring!

## 📁 Project Structure

```
research/
├── requirements.txt           # Python dependencies
├── docs/                      # Documentation
│   └── RESEARCH_GUIDE.md      # This guide
├── models/                   # Machine learning models
│   ├── course_completion/    # Course completion prediction
│   └── grade_prediction/     # Grade prediction
├── notebooks/                # Jupyter notebooks & scripts
│   ├── exploration/         # Data exploration scripts
│   ├── experiments/         # Experimental analysis
│   ├── examples/           # Usage examples
│   └── reports/            # Generated outputs
├── scripts/                # Utility scripts
│   ├── setup_environment.py
│   └── results_manager.py
└── infrastructure/         # Infrastructure setup
    └── clickhouse/         # ClickHouse configuration
```

## 🔧 Configuration

1. **Copy the configuration template:**
   ```bash
   cp config.py.example config.py
   ```

2. **Update your settings:**
   ```python
   # config.py
   CLICKHOUSE_HOST = "your-clickhouse-host"
   CLICKHOUSE_PASSWORD = "your-secure-password"
   DATA_PATH = "../../data/silver/events_v2"
   ```

## 📊 Running Experiments

### Using the Modular Pipeline

The course completion prediction model is organized into reusable modules:

```python
# Import the pipeline
from research.models.course_completion import run_full_pipeline

# Run with default settings
run_full_pipeline()

# Run with custom parameters
run_full_pipeline(
    sample_size=5000,
    horizon_days=14,
    model_type="random_forest"
)
```

### Using Individual Components

```python
# Import individual modules
from research.models.course_completion.data import data_loader
from research.models.course_completion.features import feature_extractor
from research.models.course_completion.training import model_trainer

# Create ClickHouse client
client = data_loader.create_clickhouse_client()

# Load training data
training_df = data_loader.prepare_training_data(client, sample_size=1000)

# Extract features
features_df = feature_extractor.extract_features_for_training_data(client, training_df)

# Train model
X, y, feature_columns = model_trainer.prepare_features_and_labels(features_df)
model, scaler, importance = model_trainer.train_baseline_model(X, y)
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

## 🚀 Best Practices

### 1. **Reproducible Research**
- Set random seeds: `random_state=42`
- Document all parameters and configuration
- Use version control for code and results
- Save metadata with all outputs

### 2. **Performance Optimization**
- Use sampling for initial exploration: `USING SAMPLE 0.01%`
- Leverage ClickHouse for large-scale queries
- Process data in batches when possible
- Monitor memory usage with large datasets

### 3. **Code Organization**
- Keep notebooks focused on single analyses
- Use the modular pipeline for complex experiments
- Follow the established directory structure
- Document your methodology in markdown cells

### 4. **Results Management**
- Use descriptive experiment names
- Include parameters in saved results
- Clean up old results regularly
- Version control important outputs

## 🔧 Troubleshooting

### Potential Issues

**1. Memory Issues**
```python
# Use smaller samples
USING SAMPLE 0.001% (reservoir)

# Process in chunks
for chunk in pd.read_parquet(file, chunksize=10000):
    # Process chunk
```

**2. Connection Issues**
```python
# Check ClickHouse status
docker-compose ps

# Test connection
from research.models.course_completion.data import data_loader
try:
    client = data_loader.create_clickhouse_client()
    print("✅ Connection successful")
except Exception as e:
    print(f"❌ Connection failed: {e}")
```

**3. Import Errors**
```bash
# Reinstall dependencies
cd research/
pip install -r requirements.txt

# Update Jupyter kernel
python -m ipykernel install --user --name edx-research --display-name "EdX Research"
```

## 📈 Extending the Framework

### Adding New Models

1. **Create model directory:**
   ```bash
   mkdir -p research/models/your_model/{data,features,training}
   ```

2. **Implement core modules:**
   - `config.py` - Model configuration
   - `data/data_loader.py` - Data loading utilities
   - `features/feature_extractor.py` - Feature extraction
   - `training/model_trainer.py` - Model training and evaluation

3. **Create pipeline script:**
   ```python
   # research/models/your_model/pipeline.py
   def run_full_pipeline(parameters...):
       # Your pipeline implementation
   ```

### Adding New Analyses

1. **Create exploration script:**
   ```python
   # research/notebooks/exploration/your_analysis.py
   # Your analysis code here
   ```

2. **Document in notebook:**
   ```python
   # Convert to Jupyter notebook when ready
   # jupyter nbconvert --to notebook your_analysis.py
   ```

## 📋 Research Workflow

1. **🔍 Exploration Phase**
   - Use `research/notebooks/exploration/` scripts
   - Understand data structure and patterns
   - Identify research questions

2. **🧪 Experimentation Phase**
   - Develop hypotheses in `research/notebooks/experiments/`
   - Test different approaches and parameters
   - Use modular pipeline for systematic experiments

3. **📊 Analysis Phase**
   - Generate comprehensive results using ResultsManager
   - Create visualizations and reports
   - Document findings and insights

4. **📚 Documentation Phase**
   - Update research documentation
   - Share findings with team
   - Archive important results

## 🤝 Contributing

When adding new research components:

1. **Follow the established structure**
2. **Use the ResultsManager for outputs**
3. **Document your methodology**
4. **Test your code thoroughly**
5. **Update this guide as needed**

- **Documentation:** Update guides when adding new functionality
- **Code Review:** Follow established patterns and best practices


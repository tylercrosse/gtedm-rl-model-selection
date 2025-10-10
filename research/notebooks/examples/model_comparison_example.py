#!/usr/bin/env python3
"""
Model Comparison Example

This example demonstrates how to compare different machine learning models
for course completion prediction, showcasing the flexibility of the modular framework.
"""

import sys
import os
import pandas as pd
from pathlib import Path

# Add research to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from models.course_completion import run_full_pipeline


def compare_models():
    """Compare different model types on the same dataset."""

    print("🏆 Model Comparison: Course Completion Prediction")
    print("=" * 55)

    # Model configurations to test
    models_to_test = [
        {
            "name": "Logistic Regression (Baseline)",
            "type": "baseline",
            "sample_size": 3000,
            "horizon_days": 7
        },
        {
            "name": "Random Forest",
            "type": "random_forest",
            "sample_size": 3000,
            "horizon_days": 7
        },
        {
            "name": "Gradient Boosting",
            "type": "gradient_boosting",
            "sample_size": 3000,
            "horizon_days": 7
        }
    ]

    results = []

    for i, model_config in enumerate(models_to_test, 1):
        print(f"\n🧪 Testing Model {i}/3: {model_config['name']}")
        print(f"   Sample size: {model_config['sample_size']","}")
        print(f"   Prediction horizon: {model_config['horizon_days']} days")
        print("-" * 50)

        try:
            # Run the experiment
            run_full_pipeline(
                sample_size=model_config["sample_size"],
                horizon_days=model_config["horizon_days"],
                model_type=model_config["type"]
            )

            # For demonstration, we'll simulate collecting results
            # In practice, you'd load the saved results and extract metrics
            results.append({
                "model": model_config["name"],
                "type": model_config["type"],
                "sample_size": model_config["sample_size"],
                "horizon_days": model_config["horizon_days"],
                "status": "✅ Completed"
            })

            print(f"✅ {model_config['name']} completed successfully!")

        except Exception as e:
            print(f"❌ {model_config['name']} failed: {e}")
            results.append({
                "model": model_config["name"],
                "type": model_config["type"],
                "status": f"❌ Failed: {e}"
            })

    # Display comparison summary
    print("\n📊 Model Comparison Summary:")
    print("=" * 60)

    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False))

    # Save comparison results
    output_dir = Path("./research/notebooks/reports/figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    comparison_file = output_dir / f"model_comparison_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv"
    results_df.to_csv(comparison_file, index=False)

    print(f"\n💾 Comparison results saved to: {comparison_file}")

    return results


def sensitivity_analysis():
    """Test model sensitivity to different prediction horizons."""

    print("\n📈 Sensitivity Analysis: Prediction Horizons")
    print("=" * 50)

    horizons_to_test = [3, 7, 14, 30]  # days

    for horizon in horizons_to_test:
        print(f"\n🕐 Testing {horizon}-day prediction horizon")
        print("-" * 40)

        try:
            run_full_pipeline(
                sample_size=2000,  # Smaller sample for faster testing
                horizon_days=horizon,
                model_type="baseline"
            )

            print(f"✅ {horizon}-day horizon completed successfully!")

        except Exception as e:
            print(f"❌ {horizon}-day horizon failed: {e}")


def main():
    """Main function to run all comparison experiments."""

    print("🚀 Comprehensive Model Evaluation")
    print("=" * 40)

    # Run model comparison
    print("\n1️⃣ Phase 1: Model Type Comparison")
    model_results = compare_models()

    # Run sensitivity analysis
    print("\n2️⃣ Phase 2: Sensitivity Analysis")
    sensitivity_analysis()

    # Summary
    print("\n🎯 Evaluation Complete!")
    print("\n📋 Key Insights:")
    print("   • Compare model performance across different algorithms")
    print("   • Test sensitivity to prediction horizon length")
    print("   • Identify the best approach for your use case")
    print("   • Use results to inform model selection for production")

    print("\n📁 Check outputs in: research/notebooks/reports/figures/")
    print("   • Model comparison results")
    print("   • Training data for each model")
    print("   • Feature importance rankings")

    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)

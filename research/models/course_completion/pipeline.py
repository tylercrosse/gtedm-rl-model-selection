"""
Main pipeline for the course completion prediction model.

This script orchestrates the entire machine learning pipeline:
1. Data loading and preparation
2. Feature extraction
3. Model training and evaluation
4. Results saving and reporting
"""

import os
import signal
import sys
import pandas as pd
from pathlib import Path

# Import our modular components
from .config import config
from .data.data_loader import (
    create_clickhouse_client,
    prepare_training_data,
    get_course_completion_labels_batch,
)
from .features.feature_extractor import extract_user_course_features
from .training import model_trainer


def extract_features_for_training_data(client, training_df: pd.DataFrame, horizon_days: int = None) -> pd.DataFrame:
    """Extract features for all user-course pairs in the training data."""

    if horizon_days is None:
        horizon_days = config.prediction_horizon_days

    print(f"🔄 Processing {len(training_df)} user-course pairs...")

    # Batch process completion labels for better performance
    print("📋 Getting completion labels...")
    user_ids = training_df['user_id'].tolist()
    course_ids = training_df['course_id'].tolist()
    completion_dict = get_course_completion_labels_batch(client, user_ids, course_ids)
    positive_in_sample = sum(completion_dict.values())
    print(f"✅ Completion samples found via label lookup: {positive_in_sample}")

    print("🔍 Extracting features...")
    training_data = []

    for idx, row in enumerate(training_df.iterrows()):
        # Check for shutdown request
        if model_trainer.shutdown_requested:
            print(f"\n🛑 Shutdown requested. Processed {idx} of {len(training_df)} pairs.")
            break

        if idx % 100 == 0:  # Update progress every 100 pairs for cleaner output
            print(f"  📈 Processed {idx}/{len(training_df)} pairs...")

        user_id = row[1]['user_id']
        course_id = row[1]['course_id']

        # Get completion label from pre-computed batch
        completion_label = completion_dict.get((user_id, course_id), 0)

        # Extract features
        features = extract_user_course_features(client, user_id, course_id, horizon_days)

        if features is not None:
            features['user_id'] = user_id
            features['course_id'] = course_id
            features['completion_label'] = completion_label
            training_data.append(features)

    # Create DataFrame
    if training_data:
        df = pd.DataFrame(training_data)
        print(f"✅ Created training dataset with {len(df)} samples")
        print(f"📈 Completion rate: {df['completion_label'].mean():.3f}")
        return df
    else:
        print("❌ No valid training samples found")
        return None


def save_results(training_df: pd.DataFrame, feature_importance: pd.DataFrame, model_name: str = "baseline"):
    """Save training results and feature importance to files."""

    # Create output directory relative to project root
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(script_dir)))  # Go up to project root
    results_dir = os.path.join(project_root, "research", "results")
    os.makedirs(results_dir, exist_ok=True)

    # Save training data
    training_path = os.path.join(results_dir, f"training_data_{model_name}.csv")
    training_df.to_csv(training_path, index=False)

    # Save feature importance
    importance_path = os.path.join(results_dir, f"feature_importance_{model_name}.csv")
    feature_importance.to_csv(importance_path, index=False)

    print("\n💾 Results saved to:")
    print(f"   • {training_path}")
    print(f"   • {importance_path}")


def run_full_pipeline(sample_size: int = None, horizon_days: int = None, model_type: str = "baseline"):
    """
    Run the complete ML pipeline.

    Args:
        sample_size: Number of samples to use for training
        horizon_days: Prediction horizon in days
        model_type: Type of model to train ('baseline', 'random_forest', 'gradient_boosting')
    """

    if sample_size is None:
        sample_size = config.sample_size
    if horizon_days is None:
        horizon_days = config.prediction_horizon_days

    print("🚀 Course Completion Prediction Pipeline")
    print("=" * 60)
    print(f"📊 Sample size: {sample_size}")
    print(f"📅 Prediction horizon: {horizon_days} days")
    print(f"🤖 Model type: {model_type}")

    # Set up signal handlers for graceful shutdown
    signal.signal(signal.SIGINT, model_trainer.signal_handler)
    signal.signal(signal.SIGTERM, model_trainer.signal_handler)

    # Initialize ClickHouse
    clickhouse_client = create_clickhouse_client()

    try:
        # Step 1: Prepare training data
        print(f"\n📊 Using {horizon_days}-day prediction horizon")
        user_courses_df = prepare_training_data(
            clickhouse_client,
            sample_size=sample_size,
            horizon_days=horizon_days,
        )

        if user_courses_df is None or len(user_courses_df) < 100:
            print("❌ Insufficient training data. Exiting.")
            return

        # Step 2: Extract features
        training_df = extract_features_for_training_data(clickhouse_client, user_courses_df, horizon_days)

        if training_df is None or len(training_df) < 100:
            print("❌ Insufficient feature data. Exiting.")
            return

        # Step 3: Prepare features and labels for modeling
        X, y, feature_columns = model_trainer.prepare_features_and_labels(training_df)

        # Step 4: Train the specified model
        if model_type == "baseline":
            model, scaler, feature_importance = model_trainer.train_baseline_model(X, y)
        elif model_type == "random_forest":
            model, scaler, feature_importance = model_trainer.train_random_forest_model(X, y)
        elif model_type == "gradient_boosting":
            model, scaler, feature_importance = model_trainer.train_gradient_boosting_model(X, y)
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        # Step 5: Save results
        save_results(training_df, feature_importance, model_type)

        # Summary
        print("\n🎯 Pipeline Summary:")
        print(f"   • Prediction Horizon: {horizon_days} days")
        print(f"   • Training Samples: {len(training_df)}")
        print(f"   • Features Extracted: {len(feature_columns)}")
        print(f"   • Model Accuracy: {model.score(scaler.transform(X), y):.3f}")
        print(f"   • Top Predictor: {feature_importance.iloc[0]['feature']}")

        print("\n💡 Next Steps:")
        print("   • Try different prediction horizons (3, 14, 30 days)")
        print("   • Experiment with different model types")
        print("   • Add course-specific features")
        print("   • Implement temporal cross-validation")
        print("   • Feature selection and engineering")

    finally:
        # Clean up
        print("\n🧹 Cleaning up...")
        if clickhouse_client is not None:
            clickhouse_client.close()
        print("✅ Done!")


def main():
    """Main execution function with argument parsing."""
    import argparse

    parser = argparse.ArgumentParser(description="Course Completion Prediction Pipeline")
    parser.add_argument("--sample-size", type=int, default=config.sample_size,
                       help="Number of samples for training")
    parser.add_argument("--horizon-days", type=int, default=config.prediction_horizon_days,
                       help="Prediction horizon in days")
    parser.add_argument("--model-type", type=str, default="baseline",
                       choices=["baseline", "random_forest", "gradient_boosting"],
                       help="Type of model to train")

    args = parser.parse_args()

    run_full_pipeline(
        sample_size=args.sample_size,
        horizon_days=args.horizon_days,
        model_type=args.model_type
    )


if __name__ == "__main__":
    main()

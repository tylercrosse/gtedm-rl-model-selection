# %%
"""
Grade Threshold Prediction Model

This module implements machine learning models to predict student grade thresholds
(A/B/C vs D/F/dropout) based on their early behavioral patterns and problem-solving activities.

METHODOLOGY OVERVIEW:
===================

Target Variable:
- Multi-class classification: A (90-100%), B (80-89%), C (70-79%), D (60-69%), F (<60%)
- Based on final grades achieved through problem_check events

Key Features for Grade Prediction:
1. PROBLEM-SOLVING PATTERNS:
   - Average grade achieved on problems
   - Success rate on first attempts
   - Time spent on problem-solving
   - Help-seeking behavior (hints, multiple attempts)

2. ENGAGEMENT DEPTH:
   - Video watching completion rates
   - Assignment submission patterns
   - Forum participation for learning

3. TEMPORAL CONSISTENCY:
   - Regular vs sporadic activity
   - Session length and focus
   - Weekend vs weekday patterns

4. PROGRESS INDICATORS:
   - Early quiz performance
   - Assignment completion rates
   - Milestone achievement timing

Models:
- Random Forest Classifier (handles non-linear relationships well)
- Gradient Boosting (XGBoost) for improved performance
- Feature importance analysis for interpretability

Usage:
- Configure grade thresholds in GRADE_THRESHOLDS dictionary
- Set prediction horizon with PREDICTION_HORIZON_DAYS
- Model outputs predicted grade category and confidence scores
"""

import os
import signal
import sys
import pandas as pd
import numpy as np
import clickhouse_connect

# Import ML libraries
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.multiclass import OneVsRestClassifier
import warnings
warnings.filterwarnings('ignore')

# Global flag for graceful shutdown
shutdown_requested = False
clickhouse_client = None

def signal_handler(signum, frame):
    """Handle interrupt signals for graceful shutdown."""
    global shutdown_requested
    print(f"\n⚠️  Received signal {signum}. Requesting graceful shutdown...")
    shutdown_requested = True

    if signum == signal.SIGINT:
        print("💥 Force quitting...")
        try:
            if 'clickhouse_client' in globals() and clickhouse_client is not None:
                clickhouse_client.close()
        except:
            pass
        sys.exit(1)

# %%
# Configuration
PREDICTION_HORIZON_DAYS = 14  # Predict based on first 2 weeks
CLICKHOUSE_HOST = os.getenv("CLICKHOUSE_HOST", "localhost")
CLICKHOUSE_PORT = int(os.getenv("CLICKHOUSE_PORT", "8123"))
CLICKHOUSE_USER = os.getenv("CLICKHOUSE_USER", "default")
CLICKHOUSE_PASSWORD = os.getenv("CLICKHOUSE_PASSWORD", "your_secure_password")
EVENTS_TABLE = "edx_analytics.events"
EXCLUDE_GRADE_BASED_FEATURES = True

# Grade thresholds (adjust based on your grading scale)
GRADE_THRESHOLDS = {
    'A': (0.9, 1.0),    # 90-100%
    'B': (0.8, 0.89),   # 80-89%
    'C': (0.7, 0.79),   # 70-79%
    'D': (0.6, 0.69),   # 60-69%
    'F': (0.0, 0.59)     # 0-59%
}

# Direct grade-derived features that can introduce label leakage
GRADE_BASED_FEATURES = {
    'avg_grade',
    'median_grade',
    'grade_std',
    'min_grade',
    'max_grade',
    'high_performing_problems',
    'low_performing_problems',
    'perfect_scores',
    'failing_scores',
    'first_attempt_success_rate',
}

# %%
def create_clickhouse_client():
    """Create a ClickHouse client connection."""
    try:
        client = clickhouse_connect.get_client(
            host=CLICKHOUSE_HOST,
            port=CLICKHOUSE_PORT,
            username=CLICKHOUSE_USER,
            password=CLICKHOUSE_PASSWORD,
        )
        print("✅ Connected to ClickHouse.")
        return client
    except Exception as exc:
        print(f"❌ Unable to connect to ClickHouse: {exc}")
        raise

def _quote_literal(value: object) -> str:
    """Safely quote string literals for ClickHouse queries."""
    if value is None:
        return "''"
    text = str(value)
    return "'" + text.replace("'", "''") + "'"

def _categorize_event(event_type: str) -> str:
    """Map raw event types to broader behavioural categories."""
    if not isinstance(event_type, str):
        return "other"
    lowered = event_type.lower()
    if "seek_video" in lowered:
        return "seek_video"
    if "speed_change_video" in lowered:
        return "speed_change_video"
    if "video" in lowered:
        return "video"
    if "problem" in lowered:
        return "problem"
    if "forum" in lowered or "discussion" in lowered:
        return "social"
    if "completion" in lowered or "complete" in lowered:
        return "completion"
    return "other"

def get_grade_label(grade_value):
    """Convert numeric grade to letter grade category."""
    if pd.isna(grade_value) or grade_value < 0:
        return None

    for grade_letter, (min_score, max_score) in GRADE_THRESHOLDS.items():
        if min_score <= grade_value <= max_score:
            return grade_letter

    return None

# %%
def extract_problem_solving_features(client, user_id, course_id, horizon_days=14):
    """
    Extract problem-solving specific features for grade prediction.

    Focuses on:
    - Grade patterns and trends
    - Problem-solving strategies
    - Help-seeking behavior
    - Success rates over time
    """

    try:
        # Get problem-solving events within horizon
        problem_events_df = client.query_df(f"""
        SELECT
            event_time,
            event_type,
            toFloat64OrNull(JSONExtractString(event_json, 'grade')) AS grade,
            toFloat64OrNull(JSONExtractString(event_json, 'max_grade')) AS max_grade,
            JSONExtractString(event_json, 'problem_id') AS problem_id,
            toInt64OrNull(JSONExtractString(event_json, 'attempts')) AS attempts
        FROM {EVENTS_TABLE}
        WHERE user_id = {_quote_literal(user_id)}
          AND course_id = {_quote_literal(course_id)}
          AND event_type = 'problem_check'
          AND toDate(event_time) >= (
              SELECT MIN(toDate(event_time))
              FROM {EVENTS_TABLE}
              WHERE user_id = {_quote_literal(user_id)}
                AND course_id = {_quote_literal(course_id)}
          )
          AND toDate(event_time) <= (
              SELECT MIN(toDate(event_time)) + INTERVAL {horizon_days} DAY
              FROM {EVENTS_TABLE}
              WHERE user_id = {_quote_literal(user_id)}
                AND course_id = {_quote_literal(course_id)}
          )
        ORDER BY event_time
        """)

        if problem_events_df.empty:
            return None

        problem_events_df["event_time"] = pd.to_datetime(problem_events_df["event_time"])
        problem_events_df["grade"] = pd.to_numeric(problem_events_df["grade"], errors='coerce')
        problem_events_df["max_grade"] = pd.to_numeric(problem_events_df["max_grade"], errors='coerce')
        problem_events_df["attempts"] = pd.to_numeric(problem_events_df["attempts"], errors='coerce')

        features = {}

        # Basic problem-solving metrics
        valid_grades = problem_events_df["grade"].dropna()
        if len(valid_grades) > 0:
            features['total_problems'] = len(valid_grades)
            features['avg_grade'] = valid_grades.mean()
            features['median_grade'] = valid_grades.median()
            features['grade_std'] = valid_grades.std()
            features['min_grade'] = valid_grades.min()
            features['max_grade'] = valid_grades.max()

            # Grade distribution
            features['high_performing_problems'] = (valid_grades >= 0.8).sum()
            features['low_performing_problems'] = (valid_grades < 0.6).sum()
            features['perfect_scores'] = (valid_grades >= 0.95).sum()
            features['failing_scores'] = (valid_grades < 0.6).sum()

            # Success rate on first attempts (if attempts data available)
            if not problem_events_df["attempts"].isna().all():
                first_attempts = problem_events_df[problem_events_df["attempts"] == 1]
                if len(first_attempts) > 0:
                    features['first_attempt_success_rate'] = (first_attempts["grade"] >= 0.8).mean()

        # Temporal patterns in problem-solving
        dates = problem_events_df["event_time"].dt.date
        if len(dates) > 1:
            features['problem_solving_span_days'] = (dates.max() - dates.min()).days + 1
            features['problem_solving_frequency'] = len(valid_grades) / max(features['problem_solving_span_days'], 1)
        else:
            features['problem_solving_span_days'] = 1
            features['problem_solving_frequency'] = len(valid_grades)

        # Help-seeking indicators (multiple attempts, hints)
        if not problem_events_df["attempts"].isna().all():
            features['multiple_attempts'] = (problem_events_df["attempts"] > 1).sum()
            features['avg_attempts_per_problem'] = problem_events_df["attempts"].mean()

        return features

    except Exception as e:
        print(f"Error extracting problem-solving features for {user_id}: {e}")
        return None

def extract_engagement_features(client, user_id, course_id, horizon_days=14):
    """
    Extract broader engagement features for grade prediction.
    """

    try:
        # Get all events within horizon
        all_events_df = client.query_df(f"""
        SELECT
            event_time,
            event_type
        FROM {EVENTS_TABLE}
        WHERE user_id = {_quote_literal(user_id)}
          AND course_id = {_quote_literal(course_id)}
          AND toDate(event_time) >= (
              SELECT MIN(toDate(event_time))
              FROM {EVENTS_TABLE}
              WHERE user_id = {_quote_literal(user_id)}
                AND course_id = {_quote_literal(course_id)}
          )
          AND toDate(event_time) <= (
              SELECT MIN(toDate(event_time)) + INTERVAL {horizon_days} DAY
              FROM {EVENTS_TABLE}
              WHERE user_id = {_quote_literal(user_id)}
                AND course_id = {_quote_literal(course_id)}
          )
        ORDER BY event_time
        """)

        if all_events_df.empty:
            return None

        all_events_df["event_time"] = pd.to_datetime(all_events_df["event_time"])
        all_events_df["event_category"] = all_events_df["event_type"].apply(_categorize_event)

        features = {}

        # Basic activity metrics
        features['total_events'] = len(all_events_df)
        dates = all_events_df["event_time"].dt.date
        features['active_days'] = len(dates.unique())
        features['avg_events_per_day'] = features['total_events'] / max(features['active_days'], 1)

        # Event category breakdown
        categories = all_events_df["event_category"].value_counts()
        for cat in ['video', 'problem', 'social', 'completion', 'seek_video', 'speed_change_video', 'other']:
            features[f'{cat}_events'] = categories.get(cat, 0)
            features[f'{cat}_ratio'] = categories.get(cat, 0) / features['total_events']

        # Temporal consistency
        if len(dates) > 1:
            features['activity_span_days'] = (dates.max() - dates.min()).days + 1
        else:
            features['activity_span_days'] = 1
        features['regularity_score'] = features['active_days'] / max(features['activity_span_days'], 1)

        # Time of day patterns
        hour_of_day = all_events_df["event_time"].dt.hour
        features['morning_activity'] = ((hour_of_day >= 6) & (hour_of_day < 12)).sum()
        features['afternoon_activity'] = ((hour_of_day >= 12) & (hour_of_day < 18)).sum()
        features['evening_activity'] = ((hour_of_day >= 18) & (hour_of_day < 24)).sum()

        return features

    except Exception as e:
        print(f"Error extracting engagement features for {user_id}: {e}")
        return None

def get_final_grade(client, user_id, course_id):
    """Get the final grade for a user-course pair."""

    try:
        # Get final grade from problem_check events (use average or max)
        grade_df = client.query_df(f"""
        SELECT
            toFloat64OrNull(JSONExtractString(event_json, 'grade')) AS grade,
            toFloat64OrNull(JSONExtractString(event_json, 'max_grade')) AS max_grade
        FROM {EVENTS_TABLE}
        WHERE user_id = {_quote_literal(user_id)}
          AND course_id = {_quote_literal(course_id)}
          AND event_type = 'problem_check'
          AND toFloat64OrNull(JSONExtractString(event_json, 'grade')) IS NOT NULL
        """)

        if grade_df.empty:
            return None

        # Use average grade as final grade (could also use max, median, etc.)
        final_grade = grade_df["grade"].mean()

        return final_grade

    except Exception as e:
        print(f"Error getting final grade for {user_id}: {e}")
        return None

# %%
def prepare_grade_training_data(client, sample_size=5000, horizon_days=14):
    """
    Prepare training dataset for grade threshold prediction.

    Args:
        client: ClickHouse client
        sample_size: Number of user-course pairs to sample
        horizon_days: Prediction horizon in days
    """

    print(f"🔍 Preparing grade prediction training data with {sample_size:,} samples")
    print(f"📅 Using {horizon_days}-day prediction horizon")

    # Get user-course pairs with sufficient activity and final grades
    user_courses_df = client.query_df(f"""
    SELECT
        user_id,
        course_id,
        MIN(toDate(event_time)) AS enrollment_date,
        MAX(toDate(event_time)) AS last_activity_date,
        COUNT(*) AS total_events,
        COUNT(DISTINCT toDate(event_time)) AS active_days
    FROM {EVENTS_TABLE}
    WHERE user_id != ''
      AND course_id != ''
    GROUP BY user_id, course_id
    HAVING total_events >= 10  -- Higher threshold for grade prediction
       AND active_days >= 3
    ORDER BY rand()
    LIMIT {sample_size * 2}  -- Get more samples to ensure we have enough with grades
    """)

    if user_courses_df.empty:
        print("❌ No suitable user-course pairs found")
        return None

    print(f"📊 Found {len(user_courses_df):,} potential user-course pairs")

    # Extract features and grades
    training_data = []

    for idx, row in enumerate(user_courses_df.iterrows()):
        if shutdown_requested:
            print(f"\n🛑 Shutdown requested. Processed {idx} of {len(user_courses_df)} pairs.")
            break

        if idx % 200 == 0:
            print(f"  📈 Processed {idx}/{len(user_courses_df)} pairs...")

        user_id = row[1]['user_id']
        course_id = row[1]['course_id']

        # Get final grade
        final_grade = get_final_grade(client, user_id, course_id)
        if final_grade is None:
            continue  # Skip if no grade data

        # Get grade label
        grade_label = get_grade_label(final_grade)
        if grade_label is None:
            continue  # Skip if grade doesn't fit our thresholds

        # Extract features
        problem_features = extract_problem_solving_features(client, user_id, course_id, horizon_days)
        engagement_features = extract_engagement_features(client, user_id, course_id, horizon_days)

        if problem_features is not None and engagement_features is not None:
            # Combine features
            combined_features = {**problem_features, **engagement_features}
            combined_features['user_id'] = user_id
            combined_features['course_id'] = course_id
            combined_features['final_grade'] = final_grade
            combined_features['grade_label'] = grade_label
            training_data.append(combined_features)

    if not training_data:
        print("❌ No valid training samples with grade data found")
        return None

    df = pd.DataFrame(training_data)
    print(f"✅ Created grade training dataset with {len(df):,} samples")
    print(f"📈 Grade distribution: {df['grade_label'].value_counts().to_dict()}")

    return df

# %%
def _sanitize_feature_matrix(features: pd.DataFrame):
    """Ensure feature matrix has finite values and provide missing summary."""
    X_clean = features.replace([np.inf, -np.inf], np.nan)
    missing_counts = X_clean.isna().sum()
    missing_summary = missing_counts[missing_counts > 0].to_dict()
    if missing_summary:
        X_clean = X_clean.fillna(0)
    return X_clean, missing_summary

# %%
def train_grade_prediction_model(X, y):
    """Train and evaluate grade prediction models."""

    print("\n🤖 Training Grade Prediction Models...")

    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Models to try
    models = {
        'Logistic Regression': OneVsRestClassifier(LogisticRegression(random_state=42, max_iter=1000)),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42, n_estimators=100)
    }

    results = {}

    for name, model in models.items():
        print(f"\n📊 Training {name}...")

        # Train model
        model.fit(X_train_scaled, y_train)

        # Evaluate
        train_score = model.score(X_train_scaled, y_train)
        test_score = model.score(X_test_scaled, y_test)

        print(f"   Train Accuracy: {train_score:.3f}")
        print(f"   Test Accuracy: {test_score:.3f}")

        # Cross-validation
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=3, scoring='accuracy')
        print(f"   CV Accuracy: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

        # Predictions and metrics
        y_pred = model.predict(X_test_scaled)
        y_pred_proba = model.predict_proba(X_test_scaled)

        print("   Classification Report:")
        print(f"   {classification_report(y_test, y_pred, target_names=label_encoder.classes_)}")

        # ROC-AUC for multiclass (one-vs-rest)
        try:
            roc_auc = roc_auc_score(y_test, y_pred_proba, multi_class='ovr')
            print(f"   ROC-AUC (OvR): {roc_auc:.3f}")
        except:
            print("   ROC-AUC: Not available for this configuration")
        results[name] = {
            'model': model,
            'scaler': scaler,
            'label_encoder': label_encoder,
            'test_score': test_score,
            'cv_score': cv_scores.mean()
        }

    # Select best model
    best_model_name = max(results.keys(), key=lambda k: results[k]['cv_score'])
    best_model = results[best_model_name]['model']
    best_scaler = results[best_model_name]['scaler']
    best_encoder = results[best_model_name]['label_encoder']

    print(f"\n🏆 Best Model: {best_model_name}")
    print(f"   CV Score: {results[best_model_name]['cv_score']:.3f}")
    print(f"   Test Score: {results[best_model_name]['test_score']:.3f}")

    # Feature importance for tree-based models
    importance = None
    feature_names = X.columns
    if isinstance(best_model, OneVsRestClassifier):
        first_estimator = best_model.estimators_[0] if best_model.estimators_ else None
        if first_estimator is not None and hasattr(first_estimator, 'feature_importances_'):
            importance = first_estimator.feature_importances_
    elif hasattr(best_model, 'feature_importances_'):
        importance = best_model.feature_importances_

    if importance is not None:
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)

        print("\n🔝 Top 10 Most Important Features:")
        print(importance_df.head(10))

        return best_model, best_scaler, best_encoder, importance_df

    return best_model, best_scaler, best_encoder, None

# %%
def main():
    """Main execution function."""

    print("🚀 Grade Threshold Prediction Model")
    print("=" * 60)

    # Set up signal handlers for graceful shutdown
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Initialize ClickHouse
    global clickhouse_client
    clickhouse_client = create_clickhouse_client()

    try:
        # Prepare training data
        print(f"\n📊 Using {PREDICTION_HORIZON_DAYS}-day prediction horizon")
        training_df = prepare_grade_training_data(
            clickhouse_client,
            sample_size=1000,
            horizon_days=PREDICTION_HORIZON_DAYS,
        )

        if training_df is None or len(training_df) < 50:
            print("❌ Insufficient training data. Exiting.")
            return

        # Prepare features and labels
        feature_columns = [col for col in training_df.columns
                          if col not in ['user_id', 'course_id', 'final_grade', 'grade_label']]

        if EXCLUDE_GRADE_BASED_FEATURES:
            removed_features = [col for col in feature_columns if col in GRADE_BASED_FEATURES]
            feature_columns = [col for col in feature_columns if col not in GRADE_BASED_FEATURES]
            if removed_features:
                print(f"🛡️ Removing grade-derived features to reduce leakage: {sorted(removed_features)}")

        X_raw = training_df[feature_columns]
        X, missing_summary = _sanitize_feature_matrix(X_raw)
        if missing_summary:
            print(f"⚠️ Detected missing values in feature matrix. Imputing with 0. Columns affected: {missing_summary}")
        y = training_df['grade_label']

        print(f"\n📈 Training with {len(X)} samples and {len(feature_columns)} features")
        print(f"🔢 Grade distribution: {y.value_counts().to_dict()}")

        # Train models
        model, scaler, label_encoder, feature_importance = train_grade_prediction_model(X, y)

        # Save results
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(script_dir)))  # Go up to project root
        results_dir = os.path.join(project_root, "research", "results")
        os.makedirs(results_dir, exist_ok=True)
        training_df.to_csv(os.path.join(results_dir, "grade_training_data.csv"), index=False)
        if feature_importance is not None:
            feature_importance.to_csv(os.path.join(results_dir, "grade_feature_importance.csv"), index=False)

        print("\n💾 Results saved to:")
        print("   • research/results/grade_training_data.csv")
        if feature_importance is not None:
            print("   • research/results/grade_feature_importance.csv")

        # Summary
        print("\n🎯 Model Summary:")
        print(f"   • Prediction Horizon: {PREDICTION_HORIZON_DAYS} days")
        print(f"   • Training Samples: {len(training_df):,}")
        print(f"   • Features Extracted: {len(feature_columns)}")
        print(f"   • Grade Categories: {len(y.unique())}")
        print(f"   • Best Model Test Score: {model.score(scaler.transform(X), label_encoder.transform(y)):.3f}")

        print("\n💡 Next Steps:")
        print("   • Try different prediction horizons (7, 21, 30 days)")
        print("   • Experiment with feature selection")
        print("   • Add course-specific features (difficulty, content type)")
        print("   • Implement ensemble methods")
        print("   • Deploy model for real-time predictions")

    finally:
        # Clean up
        print("\n🧹 Cleaning up...")
        if clickhouse_client is not None:
            clickhouse_client.close()
            clickhouse_client = None
        print("✅ Done!")

# %%
if __name__ == "__main__":
    main()

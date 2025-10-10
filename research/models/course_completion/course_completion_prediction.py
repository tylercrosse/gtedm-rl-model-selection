# %%
"""
Course Completion Prediction Model

This module implements a machine learning pipeline to predict whether a learner will complete
a course based on their behavioral patterns during the first week of enrollment. The model
uses early engagement indicators to identify students who are likely to complete their courses.

METHODOLOGY OVERVIEW:
====================

Data Source:
- Uses ClickHouse database containing edX platform analytics events
- Primary table: 'edx_analytics.events' with user interactions, timestamps, and event types

Training Data Preparation:
1. Sample Selection: Randomly selects user-course pairs with minimum 5 events to ensure sufficient activity
2. Label Definition: Course completion is determined by presence of 'completion' or 'complete' events
   in the user's activity history for that specific course (binary classification: 1=completed, 0=not completed)
3. Temporal Filtering: Uses only events within the first 7 days (configurable PREDICTION_HORIZON_DAYS)
   after a user's first activity in the course
4. Class Balancing: Ensures adequate representation of both completion and non-completion cases

Feature Engineering:
The model extracts 25+ behavioral features organized into several categories:

1. ACTIVITY METRICS:
   - total_events: Total number of events in prediction window
   - active_days: Number of unique days with activity
   - avg_events_per_day: Average daily activity rate
   - activity_span_days: Time span of activity in days
   - regularity_score: Consistency of daily engagement (active_days / activity_span_days)

2. EVENT TYPE DIVERSITY:
   - unique_event_types: Variety of different interaction types
   - most_common_event_ratio: Concentration in most frequent event type

3. CONTENT ENGAGEMENT (by category):
   - video_events/ratio: Video watching activities
   - problem_events/ratio: Assessment and problem-solving activities
   - social_events/ratio: Forum and discussion participation
   - completion_events/ratio: Progress milestone events
   - other_events/ratio: Miscellaneous platform interactions

4. SESSION PATTERNS:
   - num_sessions: Number of distinct learning sessions (30+ minute gaps)
   - avg_session_length: Average number of events per session

5. TEMPORAL BEHAVIOR:
   - morning_activity (6-12), afternoon_activity (12-18)
   - evening_activity (18-24), night_activity (0-6): Time-of-day preferences
   - weekend_activity, weekday_activity: Weekly activity patterns

Models and Evaluation:
- Baseline: Logistic Regression with standardized features
- Evaluation: Stratified train/test split (80/20), cross-validation, ROC-AUC scoring
- Feature Importance: Analyzes coefficient magnitudes to identify key predictors

Key Assumptions:
- Early behavior (first week) is predictive of eventual completion
- Event types reflect meaningful learning activities
- Session breaks occur after 30+ minutes of inactivity
- Course completion is reliably indicated by completion events

Limitations:
- Requires sufficient historical data for reliable predictions
- Assumes event categorization accurately reflects learning behavior
- Does not account for course-specific factors (difficulty, content type, etc.)

Usage:
- Configure PREDICTION_HORIZON_DAYS for different prediction windows
- Ensure ClickHouse connection parameters are properly set
- Model can be extended with additional algorithms (Random Forest, XGBoost)
"""

import os
import pandas as pd
import numpy as np
import signal
import sys
import clickhouse_connect

# Import ML libraries
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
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

    # Force exit if it's taking too long
    if signum == signal.SIGINT:
        print("💥 Force quitting...")
        # Clean up database connection if it exists
        try:
            if 'clickhouse_client' in globals() and clickhouse_client is not None:
                clickhouse_client.close()
        except:
            pass
        sys.exit(1)

# %%
# Configuration
PREDICTION_HORIZON_DAYS = 30  # Predict based on first week of activity
CLICKHOUSE_HOST = os.getenv("CLICKHOUSE_HOST", "localhost")
CLICKHOUSE_PORT = int(os.getenv("CLICKHOUSE_PORT", "8123"))
CLICKHOUSE_USER = os.getenv("CLICKHOUSE_USER", "default")
CLICKHOUSE_PASSWORD = os.getenv("CLICKHOUSE_PASSWORD", "your_secure_password")
EVENTS_TABLE = "edx_analytics.events"
COMPLETION_EVENT_CONDITION = """
        (
            lowerUTF8(event_type) LIKE '%grade%'
            AND lowerUTF8(event_type) LIKE '%pass%'
        )
        OR event_type IN (
            'edx.course.grade.now_passed',
            'edx.course.grade.passed.first_time'
        )
        OR lowerUTF8(event_type) LIKE '%certificate%'
    """
LEAKY_FEATURES = ['completion_events', 'completion_ratio']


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
    if "video" in lowered:
        return "video"
    if "problem" in lowered:
        return "problem"
    if "forum" in lowered or "discussion" in lowered:
        return "social"
    if "completion" in lowered or "complete" in lowered:
        return "completion"
    return "other"

# %%
def extract_user_course_features_batch(client, user_ids, course_ids, horizon_days=7):
    """
    Extract behavioral features for multiple users in courses within the prediction horizon.
    This is much more efficient than individual queries.
    """

    # Create efficient batch query for all user-course pairs at once
    try:
        if not user_ids or not course_ids:
            return pd.DataFrame()

        pairs = list(dict.fromkeys(zip(user_ids, course_ids)))
        if not pairs:
            return pd.DataFrame()

        pairs_literal = ", ".join(
            f"({_quote_literal(user_id)}, {_quote_literal(course_id)})"
            for user_id, course_id in pairs
        )

        events_df = client.query_df(f"""
        SELECT
            user_id,
            course_id,
            event_time,
            event_type
        FROM {EVENTS_TABLE}
        WHERE (user_id, course_id) IN ({pairs_literal})
        ORDER BY user_id, course_id, event_time
        """)
        if events_df.empty:
            return events_df

        events_df["event_time"] = pd.to_datetime(events_df["event_time"])
        events_df["event_category"] = events_df["event_type"].apply(_categorize_event)
        events_df["event_date"] = events_df["event_time"].dt.normalize()

        return events_df

    except Exception as e:
        print(f"Error in batch feature extraction: {e}")
        return pd.DataFrame()

def extract_user_course_features(client, user_id, course_id, horizon_days=7):
    """
    Extract behavioral features for a user in a course within the prediction horizon.

    Features include:
    - Activity frequency and regularity
    - Engagement diversity (different event types)
    - Content interaction patterns
    - Temporal behavior patterns
    """

    # Get all events for this user-course pair
    try:
        events_df = client.query_df(f"""
        SELECT
            event_time,
            event_type
        FROM {EVENTS_TABLE}
        WHERE user_id = {_quote_literal(user_id)}
          AND course_id = {_quote_literal(course_id)}
        ORDER BY event_time
        """)

        if len(events_df) == 0:
            return None

        events_df["event_time"] = pd.to_datetime(events_df["event_time"])
        events_df["event_category"] = events_df["event_type"].apply(_categorize_event)
        events_df["event_date"] = events_df["event_time"].dt.normalize()

        enrollment_date = events_df["event_time"].min().normalize()

        # Filter to prediction horizon
        horizon_end = (enrollment_date + pd.Timedelta(days=horizon_days)).normalize()
        horizon_events = events_df[events_df["event_date"] <= horizon_end]

        if len(horizon_events) == 0:
            return None

        # Calculate features
        features = {}

        # Basic activity metrics
        features['total_events'] = len(horizon_events)
        features['active_days'] = horizon_events['event_date'].nunique()
        features['avg_events_per_day'] = features['total_events'] / max(features['active_days'], 1)

        # Event type diversity
        event_types = horizon_events['event_type'].value_counts()
        features['unique_event_types'] = len(event_types)
        features['most_common_event_ratio'] = event_types.iloc[0] / features['total_events'] if len(event_types) > 0 else 0

        # Event categories
        categories = horizon_events['event_category'].value_counts()
        for cat in ['video', 'problem', 'social', 'completion', 'other']:
            features[f'{cat}_events'] = categories.get(cat, 0)
            features[f'{cat}_ratio'] = categories.get(cat, 0) / features['total_events']

        # Temporal patterns
        timestamps = horizon_events['event_time'].sort_values()
        activity_span = horizon_events['event_date']
        if len(activity_span) > 0:
            features['activity_span_days'] = (activity_span.max() - activity_span.min()).days + 1
        else:
            features['activity_span_days'] = 1

        features['regularity_score'] = features['active_days'] / max(features['activity_span_days'], 1)

        # Session patterns (assuming sessions are grouped by time gaps > 30 minutes)
        if len(timestamps) > 1:
            time_diffs = timestamps.diff().dt.total_seconds()
            session_breaks = (time_diffs > 1800).sum()  # 30 minutes
            features['num_sessions'] = session_breaks + 1
            features['avg_session_length'] = features['total_events'] / max(features['num_sessions'], 1)
        else:
            features['num_sessions'] = 1
            features['avg_session_length'] = features['total_events']

        # Time of day patterns
        hour_of_day = horizon_events['event_time'].dt.hour
        features['morning_activity'] = ((hour_of_day >= 6) & (hour_of_day < 12)).sum()
        features['afternoon_activity'] = ((hour_of_day >= 12) & (hour_of_day < 18)).sum()
        features['evening_activity'] = ((hour_of_day >= 18) & (hour_of_day < 24)).sum()
        features['night_activity'] = ((hour_of_day >= 0) & (hour_of_day < 6)).sum()

        # Weekend vs weekday
        day_of_week = horizon_events['event_time'].dt.dayofweek
        features['weekend_activity'] = (day_of_week >= 5).sum()
        features['weekday_activity'] = (day_of_week < 5).sum()

        return features

    except Exception as e:
        print(f"Error extracting features for user {user_id}, course {course_id}: {e}")
        return None

# %%
def get_course_completion_labels_batch(client, user_ids, course_ids):
    """Get completion labels for multiple user-course pairs in one query."""

    # Create temporary tables for efficient batch processing
    try:
        pairs = list(dict.fromkeys(zip(user_ids, course_ids)))
        if not pairs:
            return {}

        pairs_literal = ", ".join(
            f"({_quote_literal(user_id)}, {_quote_literal(course_id)})"
            for user_id, course_id in pairs
        )

        result_df = client.query_df(f"""
        SELECT
            user_id,
            course_id,
            max(
                if(
{COMPLETION_EVENT_CONDITION}
                    ,
                    1,
                    0
                )
            ) AS completion_flag
        FROM {EVENTS_TABLE}
        WHERE (user_id, course_id) IN ({pairs_literal})
        GROUP BY user_id, course_id
        """)

        completion_dict = {}

        if not result_df.empty:
            for _, row in result_df.iterrows():
                completion_dict[(row['user_id'], row['course_id'])] = 1 if row['completion_flag'] > 0 else 0

        for pair in pairs:
            completion_dict.setdefault(pair, 0)

        return completion_dict

    except Exception as e:
        print(f"Error in batch completion check: {e}")
        return {}

# %%
def prepare_training_data(client, sample_size=10000, horizon_days=7):
    """
    Prepare training dataset with features and completion labels.

    Args:
        client: ClickHouse client
        sample_size: Number of user-course pairs to sample for training
        horizon_days: Prediction horizon in days
    """

    print(f"🔍 Preparing training data with {sample_size:,} samples")
    print(f"📅 Using {horizon_days}-day prediction horizon")

    desired_positive = max(1, sample_size // 2)
    print(f"🎯 Targeting approximately {desired_positive} positive and {sample_size - desired_positive} negative samples.")

    # Fetch positive examples (completed courses)
    positive_pairs_df = client.query_df(f"""
        SELECT
            user_id,
            course_id,
            MIN(toDate(event_time)) AS enrollment_date,
            MAX(toDate(event_time)) AS last_activity_date,
            COUNT(*) AS total_events,
            COUNT(DISTINCT toDate(event_time)) AS active_days,
            1 AS completion_label
        FROM {EVENTS_TABLE}
        WHERE user_id != ''
          AND course_id != ''
        GROUP BY user_id, course_id
        HAVING total_events >= 5
           AND MAX(
                if(
{COMPLETION_EVENT_CONDITION}
                    ,
                    1,
                    0
                )
            ) = 1
        ORDER BY rand()
        LIMIT {sample_size}
    """)

    available_positive = len(positive_pairs_df)
    if available_positive == 0:
        print("⚠️ No positive completion examples available. Falling back to random sampling.")
        positive_pairs_df = pd.DataFrame(columns=['user_id', 'course_id', 'enrollment_date', 'last_activity_date', 'total_events', 'active_days', 'completion_label'])
        available_positive = 0

    positive_target = min(available_positive, desired_positive)
    if positive_target == 0:
        actual_positive = 0
    else:
        if available_positive > positive_target:
            positive_pairs_df = positive_pairs_df.sample(n=positive_target, random_state=42).reset_index(drop=True)
        else:
            positive_pairs_df = positive_pairs_df.reset_index(drop=True)
        actual_positive = len(positive_pairs_df)

    # Fetch negative examples (no completion)
    remaining_needed = max(0, sample_size - actual_positive)
    if actual_positive == 0:
        negative_target = sample_size
    elif actual_positive < desired_positive:
        negative_target = min(actual_positive, remaining_needed if remaining_needed > 0 else actual_positive)
    else:
        negative_target = remaining_needed

    if negative_target > 0:
        negative_pairs_df = client.query_df(f"""
            SELECT
                user_id,
                course_id,
                MIN(toDate(event_time)) AS enrollment_date,
                MAX(toDate(event_time)) AS last_activity_date,
                COUNT(*) AS total_events,
                COUNT(DISTINCT toDate(event_time)) AS active_days,
                0 AS completion_label
            FROM {EVENTS_TABLE}
            WHERE user_id != ''
              AND course_id != ''
            GROUP BY user_id, course_id
            HAVING total_events >= 5
               AND MAX(
                    if(
{COMPLETION_EVENT_CONDITION}
                        ,
                        1,
                    0
                )
            ) = 0
        ORDER BY rand()
            LIMIT {negative_target}
        """)
    else:
        negative_pairs_df = pd.DataFrame(columns=['user_id', 'course_id', 'enrollment_date', 'last_activity_date', 'total_events', 'active_days', 'completion_label'])

    actual_negative = len(negative_pairs_df)

    if actual_positive == 0 and actual_negative == 0:
        print("❌ Unable to retrieve training samples. Exiting.")
        return None

    if actual_positive < desired_positive and actual_positive > 0:
        print(f"⚠️ Only retrieved {actual_positive} positive samples (target was {desired_positive}). Reducing dataset size to maintain balance.")
    if negative_target > 0 and actual_negative < negative_target:
        print(f"⚠️ Only retrieved {actual_negative} negative samples (target was {negative_target}).")

    user_courses_df = pd.concat([positive_pairs_df, negative_pairs_df], ignore_index=True)
    user_courses_df = user_courses_df.drop_duplicates(subset=['user_id', 'course_id'])
    final_positive = int(user_courses_df.get('completion_label', pd.Series(dtype=int)).sum())
    final_negative = len(user_courses_df) - final_positive
    print(f"📊 Balanced sample assembled: {len(user_courses_df)} pairs ({final_positive} positives / {final_negative} negatives)")
    if len(user_courses_df) < sample_size:
        print(f"ℹ️ Reduced sample size from requested {sample_size} to {len(user_courses_df)} due to limited completion examples.")

    # Extract features and labels with optimized batch processing
    training_data = []
    user_ids = user_courses_df['user_id'].tolist()
    course_ids = user_courses_df['course_id'].tolist()

    print(f"🔄 Processing {len(user_courses_df):,} user-course pairs...")

    # Batch process completion labels for better performance
    print("📋 Getting completion labels...")
    completion_dict = get_course_completion_labels_batch(client, user_ids, course_ids)
    positive_in_sample = sum(completion_dict.values())
    print(f"✅ Completion samples found via label lookup: {positive_in_sample}")

    print("🔍 Extracting features...")
    for idx, row in enumerate(user_courses_df.iterrows()):
        # Check for shutdown request
        if shutdown_requested:
            print(f"\n🛑 Shutdown requested. Processed {idx} of {len(user_courses_df)} pairs.")
            break

        if idx % 100 == 0:  # Update progress every 100 pairs for cleaner output
            print(f"  📈 Processed {idx}/{len(user_courses_df)} pairs...")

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
        print(f"✅ Created training dataset with {len(df):,} samples")
        print(f"📈 Completion rate: {df['completion_label'].mean():.3f}")
        return df
    else:
        print("❌ No valid training samples found")
        return None

# %%
def train_baseline_model(X, y):
    """Train and evaluate a baseline logistic regression model."""

    print("\n🤖 Training Baseline Model (Logistic Regression)...")

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train model
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train_scaled, y_train)

    # Evaluate
    train_score = model.score(X_train_scaled, y_train)
    test_score = model.score(X_test_scaled, y_test)

    print(f"📊 Train Accuracy: {train_score:.3f}")
    print(f"📊 Test Accuracy: {test_score:.3f}")
    # Cross-validation
    y_train_counts = y_train.value_counts()
    minority_in_train = y_train_counts.min()
    cv_folds = min(5, minority_in_train) if minority_in_train >= 2 else 0

    if cv_folds >= 2:
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=cv, scoring='roc_auc')
        print(f"📊 CV ROC-AUC ({cv_folds}-fold): {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
    else:
        print("⚠️ Skipping cross-validation due to insufficient minority class samples in the training split.")

    # Predictions and detailed metrics
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

    print("\n📋 Classification Report:")
    print(classification_report(y_test, y_pred))

    print("\n📊 ROC-AUC Score:", roc_auc_score(y_test, y_pred_proba))

    # Feature importance (coefficients)
    feature_names = X.columns
    coefficients = model.coef_[0]

    # Create feature importance DataFrame
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': np.abs(coefficients),
        'coefficient': coefficients
    }).sort_values('importance', ascending=False)

    print("\n🔝 Top 10 Most Important Features:")
    print(importance_df.head(10)[['feature', 'importance', 'coefficient']])

    return model, scaler, importance_df

# %%
def main():
    """Main execution function."""

    print("🚀 Course Completion Prediction Model")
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
        training_df = prepare_training_data(
            clickhouse_client,
            sample_size=4000,
            horizon_days=PREDICTION_HORIZON_DAYS,
        )

        if training_df is None or len(training_df) < 100:
            print("❌ Insufficient training data. Exiting.")
            return

        # Prepare features and labels
        leakage_cols = [col for col in LEAKY_FEATURES if col in training_df.columns]
        if leakage_cols:
            print(f"⚠️ Dropping potential leakage features: {leakage_cols}")
            training_df = training_df.drop(columns=leakage_cols)

        feature_columns = [
            col
            for col in training_df.columns
            if col not in ['user_id', 'course_id', 'completion_label']
        ]

        X = training_df[feature_columns]
        y = training_df['completion_label']

        print(f"\n📈 Training with {len(X)} samples and {len(feature_columns)} features")
        label_counts = y.value_counts()
        print(f"🔢 Label distribution: {label_counts.to_dict()}")

        if len(label_counts) < 2:
            print("❌ Training labels contain only one class. Unable to train a classifier.")
            return

        if label_counts.min() < 2:
            print("❌ Each class needs at least 2 samples for stratified splitting. Please gather more completion examples.")
            return

        if label_counts.min() < 5:
            print("⚠️ Minority class has fewer than 5 samples. Results may be unstable.")

        # Train baseline model
        model, scaler, feature_importance = train_baseline_model(X, y)

        # Save results
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(script_dir)))  # Go up to project root
        results_dir = os.path.join(project_root, "research", "results")
        os.makedirs(results_dir, exist_ok=True)

        training_df.to_csv(os.path.join(results_dir, "training_data.csv"), index=False)
        feature_importance.to_csv(os.path.join(results_dir, "feature_importance.csv"), index=False)

        print("\n💾 Results saved to:")
        print("   • research/results/training_data.csv")
        print("   • research/results/feature_importance.csv")

        # Summary
        print("\n🎯 Model Summary:")
        print(f"   • Prediction Horizon: {PREDICTION_HORIZON_DAYS} days")
        print(f"   • Training Samples: {len(training_df):,}")
        print(f"   • Features Extracted: {len(feature_columns)}")
        print(f"   • Baseline Accuracy: {model.score(scaler.transform(X), y):.3f}")
        print(f"   • Top Predictor: {feature_importance.iloc[0]['feature']}")

        print("\n💡 Next Steps:")
        print("   • Try different prediction horizons (3, 14, 30 days)")
        print("   • Experiment with more complex models (Random Forest, XGBoost)")
        print("   • Add course-specific features")
        print("   • Implement temporal cross-validation")
        print("   • Feature selection and engineering")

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

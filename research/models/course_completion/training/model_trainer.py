"""
Model training and evaluation utilities for the course completion prediction model.
"""

import pandas as pd
import numpy as np
import signal
import sys
from typing import Tuple, Optional, Dict, Any
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from ...config import config


# Global flag for graceful shutdown
shutdown_requested = False


def signal_handler(signum: int, frame) -> None:
    """Handle interrupt signals for graceful shutdown."""
    global shutdown_requested
    print(f"\n⚠️  Received signal {signum}. Requesting graceful shutdown...")
    shutdown_requested = True

    # Force exit if it's taking too long
    if signum == signal.SIGINT:
        print("💥 Force quitting...")
        sys.exit(1)


def prepare_features_and_labels(training_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, list]:
    """Prepare features and labels for training, excluding leaky features."""

    # Drop potential leakage features
    leakage_cols = [col for col in config.leaky_features if col in training_df.columns]
    if leakage_cols:
        print(f"⚠️ Dropping potential leakage features: {leakage_cols}")
        training_df = training_df.drop(columns=leakage_cols)

    # Define feature columns
    feature_columns = [
        col for col in training_df.columns
        if col not in ['user_id', 'course_id', 'completion_label']
    ]

    X = training_df[feature_columns]
    y = training_df['completion_label']

    print(f"\n📈 Training with {len(X)} samples and {len(feature_columns)} features")
    label_counts = y.value_counts()
    print(f"🔢 Label distribution: {label_counts.to_dict()}")

    if len(label_counts) < 2:
        raise ValueError("❌ Training labels contain only one class. Unable to train a classifier.")

    if label_counts.min() < 2:
        raise ValueError("❌ Each class needs at least 2 samples for stratified splitting. Please gather more completion examples.")

    if label_counts.min() < 5:
        print("⚠️ Minority class has fewer than 5 samples. Results may be unstable.")

    return X, y, feature_columns


def train_baseline_model(X: pd.DataFrame, y: pd.Series) -> Tuple[LogisticRegression, StandardScaler, pd.DataFrame]:
    """Train and evaluate a baseline logistic regression model."""

    print("\n🤖 Training Baseline Model (Logistic Regression)...")

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.test_size, random_state=config.random_state, stratify=y
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train model
    model = LogisticRegression(random_state=config.random_state, max_iter=1000)
    model.fit(X_train_scaled, y_train)

    # Evaluate
    train_score = model.score(X_train_scaled, y_train)
    test_score = model.score(X_test_scaled, y_test)

    print(f"📊 Train Accuracy: {train_score".3f"}")
    print(f"📊 Test Accuracy: {test_score".3f"}")

    # Cross-validation
    y_train_counts = y_train.value_counts()
    minority_in_train = y_train_counts.min()
    cv_folds = min(config.cv_folds, minority_in_train) if minority_in_train >= 2 else 0

    if cv_folds >= 2:
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=config.random_state)
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=cv, scoring='roc_auc')
        print(f"📊 CV ROC-AUC ({cv_folds}-fold): {cv_scores.mean()".3f"} ± {cv_scores.std():".3f"")
    else:
        print("⚠️ Skipping cross-validation due to insufficient minority class samples in the training split.")

    # Predictions and detailed metrics
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

    print("\n📋 Classification Report:")
    print(classification_report(y_test, y_pred))

    print(f"\n📊 ROC-AUC Score: {roc_auc_score(y_test, y_pred_proba)}")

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


def train_random_forest_model(X: pd.DataFrame, y: pd.Series) -> Tuple[RandomForestClassifier, StandardScaler, pd.DataFrame]:
    """Train and evaluate a Random Forest model."""

    print("\n🌳 Training Random Forest Model...")

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.test_size, random_state=config.random_state, stratify=y
    )

    # Scale features (even for tree models, for consistency)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train model
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=config.random_state,
        n_jobs=-1
    )
    model.fit(X_train_scaled, y_train)

    # Evaluate
    train_score = model.score(X_train_scaled, y_train)
    test_score = model.score(X_test_scaled, y_test)

    print(f"📊 Train Accuracy: {train_score".3f"}")
    print(f"📊 Test Accuracy: {test_score".3f"}")

    # Cross-validation
    y_train_counts = y_train.value_counts()
    minority_in_train = y_train_counts.min()
    cv_folds = min(config.cv_folds, minority_in_train) if minority_in_train >= 2 else 0

    if cv_folds >= 2:
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=config.random_state)
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=cv, scoring='roc_auc')
        print(f"📊 CV ROC-AUC ({cv_folds}-fold): {cv_scores.mean()".3f"} ± {cv_scores.std():".3f"")
    else:
        print("⚠️ Skipping cross-validation due to insufficient minority class samples in the training split.")

    # Predictions and detailed metrics
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

    print("\n📋 Classification Report:")
    print(classification_report(y_test, y_pred))

    print(f"\n📊 ROC-AUC Score: {roc_auc_score(y_test, y_pred_proba)}")

    # Feature importance
    feature_names = X.columns

    # Create feature importance DataFrame
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)

    print("\n🔝 Top 10 Most Important Features:")
    print(importance_df.head(10))

    return model, scaler, importance_df


def train_gradient_boosting_model(X: pd.DataFrame, y: pd.Series) -> Tuple[GradientBoostingClassifier, StandardScaler, pd.DataFrame]:
    """Train and evaluate a Gradient Boosting model."""

    print("\n🚀 Training Gradient Boosting Model...")

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.test_size, random_state=config.random_state, stratify=y
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train model
    model = GradientBoostingClassifier(
        n_estimators=100,
        random_state=config.random_state
    )
    model.fit(X_train_scaled, y_train)

    # Evaluate
    train_score = model.score(X_train_scaled, y_train)
    test_score = model.score(X_test_scaled, y_test)

    print(f"📊 Train Accuracy: {train_score".3f"}")
    print(f"📊 Test Accuracy: {test_score".3f"}")

    # Cross-validation
    y_train_counts = y_train.value_counts()
    minority_in_train = y_train_counts.min()
    cv_folds = min(config.cv_folds, minority_in_train) if minority_in_train >= 2 else 0

    if cv_folds >= 2:
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=config.random_state)
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=cv, scoring='roc_auc')
        print(f"📊 CV ROC-AUC ({cv_folds}-fold): {cv_scores.mean()".3f"} ± {cv_scores.std():".3f"")
    else:
        print("⚠️ Skipping cross-validation due to insufficient minority class samples in the training split.")

    # Predictions and detailed metrics
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

    print("\n📋 Classification Report:")
    print(classification_report(y_test, y_pred))

    print(f"\n📊 ROC-AUC Score: {roc_auc_score(y_test, y_pred_proba)}")

    # Feature importance
    feature_names = X.columns

    # Create feature importance DataFrame
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)

    print("\n🔝 Top 10 Most Important Features:")
    print(importance_df.head(10))

    return model, scaler, importance_df

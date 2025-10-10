"""
Course Completion Prediction Model Package

This package provides a modular machine learning pipeline for predicting
whether a learner will complete a course based on their behavioral patterns
during the first week of enrollment.
"""

from .config import config, ModelConfig
from .pipeline import run_full_pipeline

__version__ = "1.0.0"
__all__ = ["config", "ModelConfig", "run_full_pipeline"]

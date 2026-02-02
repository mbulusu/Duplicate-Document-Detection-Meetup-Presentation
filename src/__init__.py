"""
Duplicate Document Detection Package

A machine learning approach to detect duplicate documents using:
1. TF-IDF vectorization and cosine similarity
2. Decision tree classifier with metadata features
"""

from .data_loader import DataLoader
from .similarity import SimilarityCalculator
from .classifier import DuplicateClassifier
from .pipeline import DuplicateDetectionPipeline

__version__ = "1.0.0"
__all__ = [
    "DataLoader",
    "SimilarityCalculator",
    "DuplicateClassifier",
    "DuplicateDetectionPipeline"
]

"""
Duplicate Detection Pipeline Module

This module provides a complete pipeline for detecting duplicate documents
using a 2-step approach:
1. Text Similarity (TF-IDF + Cosine Similarity) to find candidate duplicates
2. Classification (Decision Tree) using metadata to confirm duplicates
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .data_loader import DataLoader
from .similarity import SimilarityCalculator
from .classifier import DuplicateClassifier


class DuplicateDetectionPipeline:
    """
    Complete pipeline for duplicate document detection.

    This class orchestrates the entire process:
    1. Load and preprocess documents
    2. Calculate TF-IDF vectors
    3. Compute cosine similarity scores
    4. Filter candidate duplicates
    5. Prepare metadata features
    6. Classify to identify actual duplicates
    """

    def __init__(
        self,
        similarity_threshold: float = 0.87,
        random_seed: int = 123
    ):
        """
        Initialize the pipeline.

        Args:
            similarity_threshold: Threshold for filtering candidate duplicates
            random_seed: Random seed for reproducibility
        """
        self.similarity_threshold = similarity_threshold
        self.random_seed = random_seed

        # Initialize components
        self.data_loader = DataLoader(random_seed=random_seed)
        self.similarity_calculator = SimilarityCalculator()
        self.classifier = DuplicateClassifier()

        # State tracking
        self.is_fitted = False
        self.metadata: Optional[pd.DataFrame] = None
        self.target_names: Optional[List[str]] = None

    def load_20newsgroups(self, corpus_size: int = 11000) -> Dict:
        """
        Load the 20 newsgroups dataset and prepare it for processing.

        Args:
            corpus_size: Number of documents for the corpus

        Returns:
            Dictionary with data statistics
        """
        # Load data
        self.data_loader.load_20newsgroups()
        self.metadata = self.data_loader.create_metadata()
        self.target_names = self.data_loader.get_target_names()

        # Split into corpus and test
        corpus, corpus_keys, test, test_keys = self.data_loader.split_corpus_test(
            corpus_size=corpus_size
        )

        return {
            'total_documents': len(self.metadata),
            'corpus_size': len(corpus),
            'test_size': len(test),
            'num_groups': len(self.target_names)
        }

    def fit_similarity(self) -> None:
        """Fit the TF-IDF vectorizer on the corpus."""
        if self.data_loader.corpus is None:
            raise ValueError("Data not loaded. Call load_20newsgroups() first.")

        self.similarity_calculator.fit_corpus(self.data_loader.corpus)
        self.similarity_calculator.transform_test(self.data_loader.test)

    def calculate_similarity_scores(self) -> pd.DataFrame:
        """
        Calculate similarity scores between corpus and test documents.

        Returns:
            DataFrame with similarity scores
        """
        return self.similarity_calculator.calculate_similarity(
            self.data_loader.corpus_keys,
            self.data_loader.test_keys
        )

    def get_candidate_duplicates(
        self,
        similarity_scores: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Filter candidate duplicates based on similarity threshold.

        Args:
            similarity_scores: DataFrame with all similarity scores

        Returns:
            DataFrame of candidate duplicate pairs
        """
        return self.similarity_calculator.filter_candidate_duplicates(
            similarity_scores,
            threshold=self.similarity_threshold
        )

    def prepare_for_classification(
        self,
        candidate_duplicates: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Prepare candidate duplicates for classification.

        Args:
            candidate_duplicates: DataFrame of candidate pairs

        Returns:
            DataFrame with features for classification
        """
        metadata = self.data_loader.get_metadata_for_classification()

        # Prepare features
        features = self.classifier.prepare_features(
            candidate_duplicates,
            metadata,
            self.target_names
        )

        # Encode groups
        features = self.classifier.encode_groups(features, self.target_names)

        return features

    def fit_classifier(
        self,
        labeled_duplicates: List[Tuple[int, int]],
        labeled_non_duplicates: List[Tuple[int, int]],
        similarity_scores: pd.DataFrame
    ) -> None:
        """
        Train the classifier on labeled data.

        Args:
            labeled_duplicates: List of (ID1, ID2) tuples for duplicate pairs
            labeled_non_duplicates: List of (ID1, ID2) tuples for non-duplicate pairs
            similarity_scores: DataFrame with all similarity scores
        """
        # Create training data
        all_pairs = labeled_duplicates + labeled_non_duplicates
        labels = [1] * len(labeled_duplicates) + [0] * len(labeled_non_duplicates)

        # Get similarity scores for labeled pairs
        training_data = []
        valid_labels = []

        for (id1, id2), label in zip(all_pairs, labels):
            score_row = similarity_scores[
                ((similarity_scores['ID1'] == id1) & (similarity_scores['ID2'] == id2)) |
                ((similarity_scores['ID1'] == id2) & (similarity_scores['ID2'] == id1))
            ]
            if len(score_row) > 0:
                training_data.append({
                    'ID1': id1,
                    'ID2': id2,
                    'Similarity_Score': score_row.iloc[0]['Similarity_Score']
                })
                valid_labels.append(label)

        if not training_data:
            raise ValueError("No valid training pairs found")

        training_df = pd.DataFrame(training_data)
        labels_series = pd.Series(valid_labels)

        # Prepare features
        features = self.prepare_for_classification(training_df)

        # Fit classifier
        self.classifier.fit(features, labels_series, self.target_names)
        self.is_fitted = True

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        Predict duplicates for prepared features.

        Args:
            features: DataFrame with features for classification

        Returns:
            DataFrame with predictions
        """
        return self.classifier.predict(features)

    def get_duplicates(self, predictions: pd.DataFrame) -> pd.DataFrame:
        """
        Get predicted duplicates from predictions.

        Args:
            predictions: DataFrame with Predicted_Response column

        Returns:
            DataFrame of predicted duplicates
        """
        return self.classifier.get_predicted_duplicates(predictions)

    def run_pipeline(
        self,
        corpus_size: int = 11000,
        use_pretrained: bool = False,
        model_path: Optional[str] = None
    ) -> Dict:
        """
        Run the complete duplicate detection pipeline.

        Args:
            corpus_size: Number of documents for the corpus
            use_pretrained: Whether to use a pretrained classifier
            model_path: Path to pretrained model (if use_pretrained=True)

        Returns:
            Dictionary with results and statistics
        """
        print("=" * 60)
        print("DUPLICATE DOCUMENT DETECTION PIPELINE")
        print("=" * 60)

        # Step 1: Load data
        print("\n[Step 1] Loading data...")
        stats = self.load_20newsgroups(corpus_size=corpus_size)
        print(f"  Total documents: {stats['total_documents']}")
        print(f"  Corpus size: {stats['corpus_size']}")
        print(f"  Test size: {stats['test_size']}")
        print(f"  Number of groups: {stats['num_groups']}")

        # Step 2: Calculate similarity
        print("\n[Step 2] Calculating TF-IDF and similarity scores...")
        self.fit_similarity()
        similarity_scores = self.calculate_similarity_scores()
        print(f"  Top similarity scores:")
        print(similarity_scores.head())

        # Step 3: Filter candidates
        print(f"\n[Step 3] Filtering candidate duplicates (threshold={self.similarity_threshold})...")
        candidate_duplicates = self.get_candidate_duplicates(similarity_scores)

        if len(candidate_duplicates) == 0:
            print("  No candidate duplicates found!")
            return {
                'similarity_scores': similarity_scores,
                'candidate_duplicates': candidate_duplicates,
                'predicted_duplicates': pd.DataFrame(),
                'stats': stats
            }

        # Step 4: Prepare features
        print("\n[Step 4] Preparing features for classification...")
        features = self.prepare_for_classification(candidate_duplicates)
        print(f"  Feature columns: {len(features.columns)}")
        print(f"  Candidate pairs: {len(features)}")

        # Step 5: Load or create classifier
        if use_pretrained and model_path:
            print(f"\n[Step 5] Loading pretrained classifier from {model_path}...")
            self.classifier.load_model(model_path)
        else:
            print("\n[Step 5] Note: No classifier training data provided.")
            print("  Using similarity-only approach (all candidates treated as duplicates)")
            # Return all candidates as duplicates when no classifier is trained
            features['Predicted_Response'] = 1
            predicted_duplicates = features
            print(f"\n[Results] Found {len(predicted_duplicates)} predicted duplicates")
            return {
                'similarity_scores': similarity_scores,
                'candidate_duplicates': candidate_duplicates,
                'features': features,
                'predicted_duplicates': predicted_duplicates,
                'stats': stats
            }

        # Step 6: Predict
        print("\n[Step 6] Predicting duplicates...")
        predictions = self.predict(features)
        predicted_duplicates = self.get_duplicates(predictions)

        print(f"\n[Results] Found {len(predicted_duplicates)} predicted duplicates")
        if len(predicted_duplicates) > 0:
            print(predicted_duplicates)

        return {
            'similarity_scores': similarity_scores,
            'candidate_duplicates': candidate_duplicates,
            'features': features,
            'predictions': predictions,
            'predicted_duplicates': predicted_duplicates,
            'stats': stats
        }

    def save_model(self, filepath: str) -> None:
        """
        Save the trained classifier model.

        Args:
            filepath: Path to save the model
        """
        self.classifier.save_model(filepath)

    def load_model(self, filepath: str) -> None:
        """
        Load a pretrained classifier model.

        Args:
            filepath: Path to the saved model
        """
        self.classifier.load_model(filepath)
        self.is_fitted = True


def main():
    """Run the pipeline as a standalone script."""
    pipeline = DuplicateDetectionPipeline(similarity_threshold=0.87)
    results = pipeline.run_pipeline(corpus_size=11000)

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(f"Total similarity score combinations: {len(results['similarity_scores'])}")
    print(f"Candidate duplicates: {len(results['candidate_duplicates'])}")
    print(f"Predicted duplicates: {len(results['predicted_duplicates'])}")


if __name__ == "__main__":
    main()

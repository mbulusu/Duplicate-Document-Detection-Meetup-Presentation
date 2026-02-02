"""
Text Similarity Module

This module handles TF-IDF vectorization and cosine similarity calculations
for duplicate document detection.
"""

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class SimilarityCalculator:
    """
    Calculates text similarity between documents using TF-IDF and cosine similarity.

    The two-step approach:
    1. Build TF-IDF matrices for corpus and test documents
    2. Calculate cosine similarity scores between document pairs
    """

    def __init__(self):
        """Initialize the SimilarityCalculator."""
        self.tfidf_vectorizer = TfidfVectorizer()
        self.corpus_tfidf_matrix = None
        self.test_tfidf_matrix = None
        self.is_fitted = False

    def fit_corpus(self, corpus: List[str]) -> csr_matrix:
        """
        Fit the TF-IDF vectorizer on the corpus and transform it.

        Args:
            corpus: List of document texts in the corpus

        Returns:
            TF-IDF matrix for the corpus
        """
        self.corpus_tfidf_matrix = self.tfidf_vectorizer.fit_transform(corpus)
        self.is_fitted = True
        print(f"Corpus TF-IDF matrix shape: {self.corpus_tfidf_matrix.shape}")
        return self.corpus_tfidf_matrix

    def transform_test(self, test: List[str]) -> csr_matrix:
        """
        Transform test documents using the fitted TF-IDF vectorizer.

        Args:
            test: List of test document texts

        Returns:
            TF-IDF matrix for test documents
        """
        if not self.is_fitted:
            raise ValueError("Vectorizer not fitted. Call fit_corpus() first.")

        self.test_tfidf_matrix = self.tfidf_vectorizer.transform(test)
        print(f"Test TF-IDF matrix shape: {self.test_tfidf_matrix.shape}")
        return self.test_tfidf_matrix

    def calculate_similarity(
        self,
        corpus_keys: List[str],
        test_keys: List[str],
        corpus_tfidf: Optional[csr_matrix] = None,
        test_tfidf: Optional[csr_matrix] = None
    ) -> pd.DataFrame:
        """
        Calculate cosine similarity between corpus and test documents.

        Args:
            corpus_keys: List of corpus document identifiers
            test_keys: List of test document identifiers
            corpus_tfidf: Optional pre-computed corpus TF-IDF matrix
            test_tfidf: Optional pre-computed test TF-IDF matrix

        Returns:
            DataFrame with columns: ID1, ID2, Similarity_Score
        """
        if corpus_tfidf is None:
            corpus_tfidf = self.corpus_tfidf_matrix
        if test_tfidf is None:
            test_tfidf = self.test_tfidf_matrix

        if corpus_tfidf is None or test_tfidf is None:
            raise ValueError("TF-IDF matrices not available. Fit and transform first.")

        # Calculate cosine similarity matrix
        similarity_matrix = cosine_similarity(test_tfidf, corpus_tfidf)

        # Convert to DataFrame with document IDs
        results = []
        for i, test_key in enumerate(test_keys):
            for j, corpus_key in enumerate(corpus_keys):
                results.append({
                    'ID1': corpus_key,
                    'ID2': test_key,
                    'Similarity_Score': similarity_matrix[i, j]
                })

        similarity_df = pd.DataFrame(results)
        similarity_df = similarity_df.sort_values('Similarity_Score', ascending=False)
        similarity_df[['ID1', 'ID2']] = similarity_df[['ID1', 'ID2']].astype(int)

        print(f"Number of similarity score combinations: {len(similarity_df)}")
        return similarity_df

    def filter_candidate_duplicates(
        self,
        similarity_scores: pd.DataFrame,
        threshold: float = 0.87
    ) -> pd.DataFrame:
        """
        Filter candidate duplicates based on similarity threshold.

        The threshold is typically calculated as the 5th percentile of
        similarity scores from labeled duplicate pairs.

        Args:
            similarity_scores: DataFrame with similarity scores
            threshold: Minimum similarity score to be considered a candidate

        Returns:
            DataFrame of candidate duplicate pairs
        """
        candidate_duplicates = similarity_scores[
            similarity_scores['Similarity_Score'] > threshold
        ].copy()

        print(f"Similarity threshold: {threshold}")
        print(f"Number of candidate duplicates: {len(candidate_duplicates)}")

        return candidate_duplicates

    def calculate_similarity_threshold(
        self,
        labeled_duplicate_scores: List[float],
        percentile: float = 5.0
    ) -> float:
        """
        Calculate similarity threshold from labeled duplicate pairs.

        Setting the threshold at the 5th percentile means we accept
        losing 5% of duplicates without detecting them.

        Args:
            labeled_duplicate_scores: Similarity scores of known duplicate pairs
            percentile: Percentile to use for threshold calculation

        Returns:
            Calculated similarity threshold
        """
        threshold = np.percentile(labeled_duplicate_scores, percentile)
        return threshold

    def get_feature_names(self) -> List[str]:
        """
        Get the feature names (vocabulary) from the fitted vectorizer.

        Returns:
            List of feature names
        """
        if not self.is_fitted:
            raise ValueError("Vectorizer not fitted. Call fit_corpus() first.")
        return self.tfidf_vectorizer.get_feature_names_out().tolist()


def similarity(
    corpus_keys: List[str],
    corpus_tfidf_matrix: csr_matrix,
    test_keys: List[str],
    test_tfidf_matrix: csr_matrix
) -> pd.DataFrame:
    """
    Convenience function to calculate similarity (matching original presentation API).

    Args:
        corpus_keys: List of corpus document identifiers
        corpus_tfidf_matrix: TF-IDF matrix for corpus
        test_keys: List of test document identifiers
        test_tfidf_matrix: TF-IDF matrix for test documents

    Returns:
        DataFrame with columns: KF1, KF2, Similarity_Score
    """
    # Calculate cosine similarity matrix
    similarity_matrix = cosine_similarity(test_tfidf_matrix, corpus_tfidf_matrix)

    # Convert to DataFrame with document IDs
    results = []
    for i, test_key in enumerate(test_keys):
        for j, corpus_key in enumerate(corpus_keys):
            results.append({
                'KF1': corpus_key,
                'KF2': test_key,
                'Similarity_Score': similarity_matrix[i, j]
            })

    return pd.DataFrame(results)


if __name__ == "__main__":
    # Demo usage
    from data_loader import DataLoader

    # Load data
    loader = DataLoader()
    loader.load_20newsgroups()
    corpus, corpus_keys, test, test_keys = loader.split_corpus_test()

    # Calculate similarity
    calc = SimilarityCalculator()
    calc.fit_corpus(corpus)
    calc.transform_test(test)

    # Get similarity scores
    similarity_scores = calc.calculate_similarity(corpus_keys, test_keys)
    print(f"\nTop 5 similarity scores:")
    print(similarity_scores.head())

    # Filter candidates
    candidates = calc.filter_candidate_duplicates(similarity_scores, threshold=0.87)
    print(f"\nCandidate duplicates:")
    print(candidates.head())

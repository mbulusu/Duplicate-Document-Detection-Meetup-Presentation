"""
Data Loading and Preprocessing Module

This module handles loading documents and creating metadata for duplicate detection.
"""

import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn import datasets


class DataLoader:
    """
    Handles loading and preprocessing of document data for duplicate detection.

    This class supports:
    - Loading the 20 newsgroups dataset (for demo purposes)
    - Loading custom document collections
    - Creating and managing document metadata
    """

    def __init__(self, random_seed: int = 123):
        """
        Initialize the DataLoader.

        Args:
            random_seed: Seed for random number generation (used for date assignment)
        """
        self.random_seed = random_seed
        np.random.seed(random_seed)
        self.data = None
        self.metadata = None
        self.corpus = None
        self.corpus_keys = None
        self.test = None
        self.test_keys = None

    def load_20newsgroups(self) -> Dict:
        """
        Load the 20 newsgroups dataset from scikit-learn.

        Returns:
            Dictionary containing the dataset
        """
        self.data = datasets.fetch_20newsgroups()
        return self.data

    def load_custom_documents(
        self,
        documents: List[str],
        document_ids: Optional[List[str]] = None,
        groups: Optional[List[int]] = None
    ) -> pd.DataFrame:
        """
        Load custom documents for duplicate detection.

        Args:
            documents: List of document texts
            document_ids: Optional list of document identifiers
            groups: Optional list of group/category labels

        Returns:
            DataFrame with document metadata
        """
        if document_ids is None:
            document_ids = [str(i) for i in range(len(documents))]

        if groups is None:
            groups = [0] * len(documents)

        self.metadata = pd.DataFrame({
            'Document_ID': document_ids,
            'Group': groups,
            'Text': documents
        })

        return self.metadata

    def _extract_ids_from_filepaths(self, filepaths: np.ndarray) -> List[str]:
        """
        Extract document IDs from file paths.

        Args:
            filepaths: Array of file paths

        Returns:
            List of extracted document IDs
        """
        keys = []
        for path in filepaths:
            keys.append(os.path.split(path)[1])
        return keys

    def create_metadata(self, add_dates: bool = True, date_range_days: int = 180) -> pd.DataFrame:
        """
        Create metadata DataFrame from the loaded dataset.

        This includes:
        - Document IDs (extracted from file paths)
        - Group labels
        - Document text
        - Document lengths
        - Randomly assigned dates (for demo purposes)

        Args:
            add_dates: Whether to add random dates to documents
            date_range_days: Number of days in the past for date range

        Returns:
            DataFrame with document metadata
        """
        if self.data is None:
            raise ValueError("No data loaded. Call load_20newsgroups() first.")

        # Extract IDs from filepaths
        filepaths = self.data.filenames.astype(str)
        keys = self._extract_ids_from_filepaths(filepaths)

        # Create base metadata DataFrame
        self.metadata = pd.DataFrame(keys, columns=['Document_ID'])
        self.metadata['Group'] = self.data.target
        self.metadata['Text'] = self.data.data

        # Handle duplicate IDs across groups
        self.metadata['Document_ID'] = self.metadata['Document_ID'].astype(int)
        dupes = self.metadata.Document_ID.duplicated(keep='first')
        max_id = self.metadata.Document_ID.max() + 1
        new_id = range(max_id, max_id + dupes.sum())
        self.metadata.loc[dupes, 'Document_ID'] = new_id

        # Calculate document lengths
        lengths = [len(text) for text in self.metadata['Text']]
        self.metadata['Length'] = lengths

        # Add random dates if requested
        if add_dates:
            np.random.seed(self.random_seed)
            date_list = pd.date_range(
                datetime.now() - timedelta(date_range_days),
                datetime.now(),
                freq='D'
            )
            dates = [np.random.choice(date_list, replace=True)
                    for _ in self.metadata['Document_ID']]
            self.metadata['Date'] = dates

        return self.metadata

    def split_corpus_test(
        self,
        corpus_size: int = 11000
    ) -> Tuple[List[str], List[str], List[str], List[str]]:
        """
        Split data into corpus and test sets.

        Args:
            corpus_size: Number of documents for the corpus

        Returns:
            Tuple of (corpus, corpus_keys, test, test_keys)
        """
        if self.data is None:
            raise ValueError("No data loaded. Call load_20newsgroups() first.")

        # Get keys
        filepaths = self.data.filenames.astype(str)
        keys = self._extract_ids_from_filepaths(filepaths)

        # Split data
        self.corpus = self.data.data[:corpus_size]
        self.corpus_keys = keys[:corpus_size]

        self.test = self.data.data[corpus_size:]
        self.test_keys = keys[corpus_size:]

        print(f"Corpus size: {len(self.corpus_keys)}")
        print(f"Test size: {len(self.test_keys)}")

        return self.corpus, self.corpus_keys, self.test, self.test_keys

    def get_target_names(self) -> List[str]:
        """
        Get the target/group names from the dataset.

        Returns:
            List of target names
        """
        if self.data is None:
            raise ValueError("No data loaded. Call load_20newsgroups() first.")
        return self.data.target_names

    def get_metadata_for_classification(self) -> pd.DataFrame:
        """
        Get metadata columns needed for classification (without text).

        Returns:
            DataFrame with Document_ID, Group, Length, Date columns
        """
        if self.metadata is None:
            raise ValueError("No metadata created. Call create_metadata() first.")

        return self.metadata[['Document_ID', 'Group', 'Length', 'Date']].copy()


if __name__ == "__main__":
    # Demo usage
    loader = DataLoader()

    # Load 20 newsgroups dataset
    data = loader.load_20newsgroups()
    print(f"Dataset keys: {data.keys()}")

    # Create metadata
    metadata = loader.create_metadata()
    print(f"\nMetadata shape: {metadata.shape}")
    print(f"Rows: {len(metadata)}")
    print(f"Distinct IDs: {len(metadata['Document_ID'].drop_duplicates())}")
    print(f"Distinct Groups: {len(metadata['Group'].drop_duplicates())}")

    # Split into corpus and test
    corpus, corpus_keys, test, test_keys = loader.split_corpus_test()

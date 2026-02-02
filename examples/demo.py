#!/usr/bin/env python3
"""
Duplicate Document Detection Demo

This script demonstrates the complete workflow for detecting duplicate documents
using the 20 newsgroups dataset.

Based on the meetup presentation: "Duplicate Document Detection with Python"
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import os
import pickle
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from sklearn import datasets
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier


def main():
    """Run the complete duplicate detection demo."""
    print("=" * 70)
    print("DUPLICATE DOCUMENT DETECTION DEMO")
    print("Based on the Meetup Presentation")
    print("=" * 70)

    # =========================================================================
    # STEP 1: GET DATA
    # =========================================================================
    print("\n" + "-" * 70)
    print("STEP 1: GET DATA")
    print("-" * 70)

    # Get data into a variable
    data = datasets.fetch_20newsgroups()
    print(f"Dataset keys: {data.keys()}")
    print(f"Total articles: {len(data.data)}")

    # Extract IDs from filepaths
    filepaths = data.filenames.astype(str)
    keys = []
    for path in filepaths:
        keys.append(os.path.split(path)[1])

    print(f"Sample keys: {keys[0:5]}")

    # =========================================================================
    # STEP 2: CREATE METADATA
    # =========================================================================
    print("\n" + "-" * 70)
    print("STEP 2: CREATE METADATA")
    print("-" * 70)

    # Create a dataframe with metadata columns
    metadata = pd.DataFrame(keys, columns=['Document_ID'])
    metadata['Group'] = data.target
    metadata['Text'] = data.data

    # Get stats on dataset
    print(f"Rows: {len(metadata)}")
    print(f"Distinct IDs: {len(metadata['Document_ID'].drop_duplicates())}")
    print(f"Distinct Groups: {len(metadata['Group'].drop_duplicates())}")

    # Handle duplicate IDs
    metadata['Document_ID'] = metadata['Document_ID'].astype(int)
    dupes = metadata.Document_ID.duplicated(keep='first')
    max_id = metadata.Document_ID.max() + 1
    new_id = range(max_id, max_id + dupes.sum())
    metadata.loc[dupes, 'Document_ID'] = new_id

    print(f"\nAfter deduplication:")
    print(f"Rows: {len(metadata)}")
    print(f"Distinct IDs: {len(metadata['Document_ID'].drop_duplicates())}")

    # Calculate length as derived variable
    lengths = [len(text) for text in metadata['Text']]
    metadata['Length'] = lengths

    # Add dates (random for demo)
    np.random.seed(123)
    date_list = pd.date_range(
        datetime.now() - timedelta(180),
        datetime.now(),
        freq='D'
    )
    dates = [np.random.choice(date_list, replace=True) for _ in metadata['Document_ID']]
    metadata['Date'] = dates

    # Final Metadata
    metadata = metadata[['Document_ID', 'Group', 'Length', 'Date']]
    print(f"\nMetadata columns: {metadata.columns.tolist()}")
    print(metadata.head())

    # =========================================================================
    # STEP 3: GET TEXT SIMILARITY
    # =========================================================================
    print("\n" + "-" * 70)
    print("STEP 3: GET TEXT SIMILARITY")
    print("-" * 70)

    # Split data into existing corpus and test articles
    corpus = data.data[0:11000]
    corpus_keys = keys[0:11000]
    print(f"Corpus size: {len(corpus_keys)}")

    test = data.data[11000:11314]
    test_keys = keys[11000:11314]
    print(f"Test size: {len(test_keys)}")

    # Build TFIDF Matrices
    print("\nBuilding TF-IDF matrices...")
    tfidf = TfidfVectorizer()
    corpus_tfidf_matrix = tfidf.fit_transform(corpus)
    print(f"Corpus TF-IDF matrix shape: {corpus_tfidf_matrix.shape}")

    test_tfidf_matrix = tfidf.transform(test)
    print(f"Test TF-IDF matrix shape: {test_tfidf_matrix.shape}")

    # Calculate similarity scores
    print("\nCalculating cosine similarity...")
    similarity_matrix = cosine_similarity(test_tfidf_matrix, corpus_tfidf_matrix)

    # Convert to DataFrame
    results = []
    for i, test_key in enumerate(test_keys):
        for j, corpus_key in enumerate(corpus_keys):
            results.append({
                'ID1': corpus_key,
                'ID2': test_key,
                'Similarity_Score': similarity_matrix[i, j]
            })

    similarity_scores = pd.DataFrame(results)
    similarity_scores = similarity_scores.sort_values('Similarity_Score', ascending=False)
    similarity_scores[['ID1', 'ID2']] = similarity_scores[['ID1', 'ID2']].astype(int)

    print(f"\nNumber of similarity score combinations: {len(similarity_scores)}")
    print("\nTop 5 similarity scores:")
    print(similarity_scores.head())

    # =========================================================================
    # STEP 4: FILTER CANDIDATE DUPLICATES
    # =========================================================================
    print("\n" + "-" * 70)
    print("STEP 4: FILTER CANDIDATE DUPLICATES")
    print("-" * 70)

    # Filter data by similarity threshold to get candidate duplicates
    similarity_threshold = 0.87  # 5% loss in detection
    candidate_duplicates = similarity_scores[
        similarity_scores['Similarity_Score'] > similarity_threshold
    ].copy()
    print(f"Similarity threshold: {similarity_threshold}")
    print(f"Number of candidate duplicates: {len(candidate_duplicates)}")

    if len(candidate_duplicates) == 0:
        print("\nNo candidate duplicates found above threshold!")
        return

    # =========================================================================
    # STEP 5: GET METADATA FOR CANDIDATE DUPLICATES
    # =========================================================================
    print("\n" + "-" * 70)
    print("STEP 5: GET METADATA FOR CANDIDATE DUPLICATES")
    print("-" * 70)

    # Merge metadata features with candidate duplicates
    candidate_duplicates = candidate_duplicates.merge(
        metadata,
        how='inner',
        left_on='ID1',
        right_on='Document_ID'
    ).rename(columns={
        'Document_ID': 'Document_ID1',
        'Group': 'Group_ID1',
        'Length': 'Length_ID1',
        'Date': 'Date_ID1'
    })

    candidate_duplicates = candidate_duplicates.merge(
        metadata,
        how='inner',
        left_on='ID2',
        right_on='Document_ID'
    ).rename(columns={
        'Document_ID': 'Document_ID2',
        'Group': 'Group_ID2',
        'Length': 'Length_ID2',
        'Date': 'Date_ID2'
    })

    # Feature-Engineering: Calculate derived variables
    candidate_duplicates['Same_Group'] = np.where(
        candidate_duplicates['Group_ID1'] == candidate_duplicates['Group_ID2'], 1, 0
    )
    candidate_duplicates['Length_Difference'] = abs(
        candidate_duplicates['Length_ID1'] - candidate_duplicates['Length_ID2']
    )
    candidate_duplicates['Date_Difference'] = (
        abs(candidate_duplicates['Date_ID1'] - candidate_duplicates['Date_ID2'])
    ) / np.timedelta64(1, 'D')

    # Keep only useful variables
    candidate_duplicates = candidate_duplicates[[
        'ID1', 'ID2', 'Similarity_Score',
        'Length_ID1', 'Length_ID2',
        'Group_ID1', 'Group_ID2',
        'Same_Group', 'Length_Difference', 'Date_Difference'
    ]]
    candidate_duplicates = candidate_duplicates.set_index(['ID1', 'ID2'], drop=True)

    print(f"Candidate duplicates with metadata:")
    print(candidate_duplicates)

    # =========================================================================
    # STEP 6: PREPARE DATA FOR CLASSIFICATION
    # =========================================================================
    print("\n" + "-" * 70)
    print("STEP 6: PREPARE DATA FOR CLASSIFICATION")
    print("-" * 70)

    # Remove duplicate rows and clip outliers
    candidate_duplicates = candidate_duplicates.drop_duplicates()
    candidate_duplicates = candidate_duplicates.clip()

    # One-hot encode group columns
    enc = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    all_groups = np.arange(20).reshape(-1, 1)  # 20 newsgroups
    enc.fit(all_groups)

    # Encode Group_ID1
    encoded_data_ID1 = enc.transform(
        candidate_duplicates['Group_ID1'].values.reshape(-1, 1)
    )
    ID1_columns = [f'ID1_{name}' for name in data.target_names]
    encoded_data_ID1 = pd.DataFrame(
        encoded_data_ID1,
        index=candidate_duplicates.index,
        columns=ID1_columns
    )

    # Encode Group_ID2
    encoded_data_ID2 = enc.transform(
        candidate_duplicates['Group_ID2'].values.reshape(-1, 1)
    )
    ID2_columns = [f'ID2_{name}' for name in data.target_names]
    encoded_data_ID2 = pd.DataFrame(
        encoded_data_ID2,
        index=candidate_duplicates.index,
        columns=ID2_columns
    )

    # Concatenate encoded data
    encoded_data = pd.concat([encoded_data_ID1, encoded_data_ID2], axis=1)
    candidate_duplicates = pd.concat([candidate_duplicates, encoded_data], axis=1)

    # Remove un-encoded Group columns
    candidate_duplicates = candidate_duplicates.drop(['Group_ID1', 'Group_ID2'], axis=1)

    print(f"Features prepared: {candidate_duplicates.shape}")
    print(f"Feature columns: {len(candidate_duplicates.columns)}")

    # =========================================================================
    # STEP 7: CLASSIFICATION (Simple rule-based for demo)
    # =========================================================================
    print("\n" + "-" * 70)
    print("STEP 7: CLASSIFICATION")
    print("-" * 70)

    # Note: In the original presentation, a pre-trained classifier was used.
    # For this demo, we'll use a simple rule-based approach that mimics
    # what the decision tree learned:
    # - High similarity (>0.97) + large date difference (>30 days) = NOT duplicate
    # - Otherwise = duplicate candidate
    print("\nUsing rule-based classification (mimicking decision tree):")
    print("  Rule: Similarity > 0.97 AND Date_Difference > 30 days => NOT duplicate")
    print("  Rule: Otherwise => Duplicate")

    candidate_duplicates['Predicted_Response'] = np.where(
        (candidate_duplicates['Similarity_Score'] > 0.9723) &
        (candidate_duplicates['Date_Difference'] > 30.5),
        0,  # Not duplicate (high similarity non-duplicate)
        1   # Duplicate
    )

    # Filter predicted duplicates
    predicted_duplicates = candidate_duplicates[
        candidate_duplicates['Predicted_Response'] == 1
    ]

    # =========================================================================
    # RESULTS
    # =========================================================================
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)

    print(f"\nTotal similarity combinations: {len(similarity_scores)}")
    print(f"Candidate duplicates: {len(candidate_duplicates)}")
    print(f"Predicted duplicates: {len(predicted_duplicates)}")

    if len(predicted_duplicates) > 0:
        print("\nPredicted duplicate pairs:")
        display_cols = ['Similarity_Score', 'Same_Group', 'Length_Difference', 'Date_Difference']
        print(predicted_duplicates[display_cols])

    print("\nNote: Documents with high similarity but filed >30 days apart are")
    print("classified as 'High Similarity Non-Duplicates' (e.g., quarterly reports)")

    print("\n" + "=" * 70)
    print("DEMO COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()

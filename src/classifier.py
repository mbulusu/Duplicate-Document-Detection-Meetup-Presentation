"""
Duplicate Classifier Module

This module handles the classification of candidate duplicates using
a decision tree classifier with metadata features.
"""

import pickle
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_graphviz


class DuplicateClassifier:
    """
    Decision Tree Classifier for determining if candidate duplicates are actual duplicates.

    Uses metadata features to distinguish between:
    - Actual duplicates (same content, similar filing time)
    - High similarity non-duplicates (similar content but filed far apart)
    """

    def __init__(self, random_state: int = 42):
        """
        Initialize the DuplicateClassifier.

        Args:
            random_state: Random state for reproducibility
        """
        self.classifier = DecisionTreeClassifier(random_state=random_state)
        self.encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        self.is_fitted = False
        self.target_names: Optional[List[str]] = None
        self.feature_columns: Optional[List[str]] = None

    def prepare_features(
        self,
        candidate_duplicates: pd.DataFrame,
        metadata: pd.DataFrame,
        target_names: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Prepare features for classification from candidate duplicates.

        Merges metadata and creates derived features:
        - Same_Group: Whether both documents are in the same group
        - Length_Difference: Absolute difference in document lengths
        - Date_Difference: Absolute difference in filing dates (days)

        Args:
            candidate_duplicates: DataFrame with ID1, ID2, Similarity_Score
            metadata: DataFrame with Document_ID, Group, Length, Date
            target_names: List of group/target names for one-hot encoding

        Returns:
            DataFrame with all features prepared for classification
        """
        self.target_names = target_names

        # Merge metadata for ID1
        df = candidate_duplicates.merge(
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

        # Merge metadata for ID2
        df = df.merge(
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

        # Calculate derived features
        df['Same_Group'] = np.where(df['Group_ID1'] == df['Group_ID2'], 1, 0)
        df['Length_Difference'] = abs(df['Length_ID1'] - df['Length_ID2'])
        df['Date_Difference'] = (
            abs(df['Date_ID1'] - df['Date_ID2'])
        ) / np.timedelta64(1, 'D')

        # Keep useful columns
        df = df[[
            'ID1', 'ID2', 'Similarity_Score',
            'Length_ID1', 'Length_ID2',
            'Group_ID1', 'Group_ID2',
            'Same_Group', 'Length_Difference', 'Date_Difference'
        ]]

        # Set index
        df = df.set_index(['ID1', 'ID2'], drop=True)

        return df

    def encode_groups(
        self,
        df: pd.DataFrame,
        target_names: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        One-hot encode group columns.

        Args:
            df: DataFrame with Group_ID1 and Group_ID2 columns
            target_names: List of group names for column naming

        Returns:
            DataFrame with encoded group columns
        """
        if target_names is None:
            target_names = self.target_names

        if target_names is None:
            target_names = [str(i) for i in range(20)]  # Default for 20 newsgroups

        # Remove duplicates and clip outliers
        df = df.drop_duplicates()
        df = df.clip()

        # Fit encoder if not already fitted
        if not hasattr(self.encoder, 'categories_') or self.encoder.categories_ is None:
            all_groups = np.arange(len(target_names)).reshape(-1, 1)
            self.encoder.fit(all_groups)

        # Encode Group_ID1
        encoded_ID1 = self.encoder.transform(
            df['Group_ID1'].values.reshape(-1, 1)
        )
        ID1_columns = [f'ID1_{name}' for name in target_names]
        encoded_ID1_df = pd.DataFrame(
            encoded_ID1,
            index=df.index,
            columns=ID1_columns
        )

        # Encode Group_ID2
        encoded_ID2 = self.encoder.transform(
            df['Group_ID2'].values.reshape(-1, 1)
        )
        ID2_columns = [f'ID2_{name}' for name in target_names]
        encoded_ID2_df = pd.DataFrame(
            encoded_ID2,
            index=df.index,
            columns=ID2_columns
        )

        # Concatenate encoded columns
        df = pd.concat([df, encoded_ID1_df, encoded_ID2_df], axis=1)

        # Remove original group columns
        df = df.drop(['Group_ID1', 'Group_ID2'], axis=1)

        # Store feature columns
        self.feature_columns = df.columns.tolist()

        return df

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        target_names: Optional[List[str]] = None
    ) -> 'DuplicateClassifier':
        """
        Fit the classifier on labeled training data.

        Args:
            X: Feature DataFrame (from prepare_features + encode_groups)
            y: Binary labels (1 = duplicate, 0 = not duplicate)
            target_names: List of group names for encoding

        Returns:
            Self for chaining
        """
        self.target_names = target_names
        self.feature_columns = X.columns.tolist()
        self.classifier.fit(X, y)
        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Predict duplicates for candidate pairs.

        Args:
            X: Feature DataFrame (same structure as training data)

        Returns:
            DataFrame with predictions added
        """
        if not self.is_fitted:
            raise ValueError("Classifier not fitted. Call fit() first.")

        predictions = self.classifier.predict(X)
        result = X.copy()
        result['Predicted_Response'] = predictions

        return result

    def get_predicted_duplicates(self, predictions: pd.DataFrame) -> pd.DataFrame:
        """
        Filter to get only predicted duplicates.

        Args:
            predictions: DataFrame with Predicted_Response column

        Returns:
            DataFrame of predicted duplicates
        """
        return predictions[predictions['Predicted_Response'] == 1]

    def save_model(self, filepath: str) -> None:
        """
        Save the trained classifier to a file.

        Args:
            filepath: Path to save the model
        """
        model_data = {
            'classifier': self.classifier,
            'encoder': self.encoder,
            'target_names': self.target_names,
            'feature_columns': self.feature_columns
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"Model saved to {filepath}")

    def load_model(self, filepath: str) -> None:
        """
        Load a trained classifier from a file.

        Args:
            filepath: Path to the saved model
        """
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)

        self.classifier = model_data['classifier']
        self.encoder = model_data['encoder']
        self.target_names = model_data.get('target_names')
        self.feature_columns = model_data.get('feature_columns')
        self.is_fitted = True
        print(f"Model loaded from {filepath}")

    def export_tree(self, filepath: str, feature_names: Optional[List[str]] = None) -> str:
        """
        Export the decision tree to DOT format for visualization.

        Args:
            filepath: Path to save the DOT file
            feature_names: List of feature names

        Returns:
            DOT format string
        """
        if not self.is_fitted:
            raise ValueError("Classifier not fitted. Call fit() first.")

        if feature_names is None:
            feature_names = self.feature_columns

        dot_data = export_graphviz(
            self.classifier,
            out_file=None,
            feature_names=feature_names,
            class_names=['Not Duplicate', 'Duplicate'],
            filled=True,
            rounded=True,
            special_characters=True
        )

        with open(filepath, 'w') as f:
            f.write(dot_data)

        return dot_data

    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get feature importance from the trained classifier.

        Returns:
            DataFrame with feature names and their importance scores
        """
        if not self.is_fitted:
            raise ValueError("Classifier not fitted. Call fit() first.")

        importance = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': self.classifier.feature_importances_
        })
        importance = importance.sort_values('importance', ascending=False)

        return importance


def create_training_data(
    similarity_scores: pd.DataFrame,
    metadata: pd.DataFrame,
    labeled_duplicates: List[Tuple[int, int]],
    labeled_non_duplicates: List[Tuple[int, int]],
    similarity_threshold: float = 0.87
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Create training data from labeled duplicate and non-duplicate pairs.

    Args:
        similarity_scores: DataFrame with all similarity scores
        metadata: DataFrame with document metadata
        labeled_duplicates: List of (ID1, ID2) tuples for duplicate pairs
        labeled_non_duplicates: List of (ID1, ID2) tuples for non-duplicate pairs
        similarity_threshold: Threshold for filtering candidates

    Returns:
        Tuple of (features DataFrame, labels Series)
    """
    # Create labels
    all_pairs = labeled_duplicates + labeled_non_duplicates
    labels = [1] * len(labeled_duplicates) + [0] * len(labeled_non_duplicates)

    # Filter similarity scores for labeled pairs
    pair_scores = []
    for id1, id2 in all_pairs:
        score_row = similarity_scores[
            (similarity_scores['ID1'] == id1) &
            (similarity_scores['ID2'] == id2)
        ]
        if len(score_row) == 0:
            # Try reverse order
            score_row = similarity_scores[
                (similarity_scores['ID1'] == id2) &
                (similarity_scores['ID2'] == id1)
            ]
        if len(score_row) > 0:
            pair_scores.append(score_row.iloc[0].to_dict())

    if not pair_scores:
        raise ValueError("No matching pairs found in similarity scores")

    training_df = pd.DataFrame(pair_scores)

    return training_df, pd.Series(labels[:len(training_df)])


if __name__ == "__main__":
    # Demo usage
    print("DuplicateClassifier module loaded successfully")
    print("Use with the pipeline module for full functionality")

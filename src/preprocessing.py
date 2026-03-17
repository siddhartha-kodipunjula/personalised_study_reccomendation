"""Data preprocessing pipeline for cleaning, encoding and scaling features."""

from __future__ import annotations

from typing import List

import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, MultiLabelBinarizer


class DataPreprocessor:
    """Preprocess student-course interaction data for downstream modules."""

    def __init__(self) -> None:
        self.numeric_columns = [
            "quiz_score",
            "completion_percentage",
            "time_spent_hours",
            "difficulty_level",
        ]
        self.categorical_columns = ["subject", "course_tags"]
        self.subject_encoder = LabelEncoder()
        self.tag_binarizer = MultiLabelBinarizer()
        self.scaler = MinMaxScaler()
        self._is_fitted = False

    @staticmethod
    def _split_tags(tag_text: str) -> List[str]:
        """Split raw tag strings into tokens."""
        if pd.isna(tag_text) or not str(tag_text).strip():
            return ["unknown"]
        return [tag.strip() for tag in str(tag_text).split("|") if tag.strip()]

    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fill missing values using robust defaults."""
        cleaned = df.copy()

        for column in self.numeric_columns:
            median_value = cleaned[column].median()
            cleaned[column] = cleaned[column].fillna(median_value)

        for column in self.categorical_columns:
            mode_value = cleaned[column].mode(dropna=True)
            fallback = mode_value.iloc[0] if not mode_value.empty else "unknown"
            cleaned[column] = cleaned[column].fillna(fallback)

        return cleaned

    def encode_categorical_features(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        """Encode subject labels and multi-valued course tags."""
        encoded = df.copy()

        if fit:
            encoded["subject_encoded"] = self.subject_encoder.fit_transform(encoded["subject"])
        else:
            label_mapping = {
                label: index for index, label in enumerate(self.subject_encoder.classes_)
            }
            encoded["subject_encoded"] = encoded["subject"].map(label_mapping).fillna(-1).astype(int)

        split_tags = encoded["course_tags"].apply(self._split_tags)
        if fit:
            tag_matrix = self.tag_binarizer.fit_transform(split_tags)
        else:
            tag_matrix = self.tag_binarizer.transform(split_tags)

        tag_columns = [f"tag_{tag}" for tag in self.tag_binarizer.classes_]
        tag_df = pd.DataFrame(tag_matrix, columns=tag_columns, index=encoded.index)
        encoded = pd.concat([encoded, tag_df], axis=1)
        return encoded

    def normalize_numerical_features(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        """Normalize key numerical performance columns to [0, 1]."""
        normalized = df.copy()
        values = normalized[self.numeric_columns]

        if fit:
            scaled_values = self.scaler.fit_transform(values)
        else:
            scaled_values = self.scaler.transform(values)

        for idx, column in enumerate(self.numeric_columns):
            normalized[f"{column}_scaled"] = scaled_values[:, idx]

        return normalized

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit preprocessing artifacts and transform the dataset."""
        processed = self.handle_missing_values(df)
        processed = self.encode_categorical_features(processed, fit=True)
        processed = self.normalize_numerical_features(processed, fit=True)
        self._is_fitted = True
        return processed

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform new data using pre-fitted preprocessing artifacts."""
        if not self._is_fitted:
            raise RuntimeError("DataPreprocessor is not fitted. Call fit_transform first.")

        processed = self.handle_missing_values(df)
        processed = self.encode_categorical_features(processed, fit=False)
        processed = self.normalize_numerical_features(processed, fit=False)
        return processed


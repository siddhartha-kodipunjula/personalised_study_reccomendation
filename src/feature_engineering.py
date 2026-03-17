"""Feature engineering module for course-level vector representations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder


@dataclass
class CourseFeatureArtifacts:
    """Artifacts produced after fitting the course feature engineering pipeline."""

    course_catalog: pd.DataFrame
    feature_matrix: csr_matrix
    feature_names: List[str]
    course_id_to_index: Dict[str, int]


class CourseFeatureEngineer:
    """Generate feature vectors for courses based on tags, subject and difficulty."""

    def __init__(self) -> None:
        self.tag_vectorizer = TfidfVectorizer(
            tokenizer=lambda tags: tags.split("|"),
            token_pattern=None,
            lowercase=True,
        )

        try:
            self.subject_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
        except TypeError:
            self.subject_encoder = OneHotEncoder(handle_unknown="ignore", sparse=True)

        self.difficulty_scaler = MinMaxScaler()
        self._is_fitted = False

    @staticmethod
    def _build_course_catalog(df: pd.DataFrame) -> pd.DataFrame:
        """Create one canonical row per course."""
        return (
            df[["course_id", "course_name", "subject", "difficulty_level", "course_tags"]]
            .drop_duplicates(subset=["course_id"])
            .sort_values("course_id")
            .reset_index(drop=True)
        )

    def _get_feature_names(self) -> List[str]:
        """Collect generated feature names for model transparency."""
        tag_names = [f"tag::{name}" for name in self.tag_vectorizer.get_feature_names_out()]
        subject_names = [
            f"subject::{name}"
            for name in self.subject_encoder.get_feature_names_out(["subject"])
        ]
        return tag_names + subject_names + ["difficulty_scaled"]

    def create_course_feature_matrix(self, df: pd.DataFrame) -> CourseFeatureArtifacts:
        """
        Fit vectorizers and return sparse course feature matrix.

        Features:
            - TF-IDF vectors from course tags
            - One-hot encoding from subject
            - Min-max scaled difficulty
        """
        course_catalog = self._build_course_catalog(df)

        tag_matrix = self.tag_vectorizer.fit_transform(course_catalog["course_tags"].fillna("unknown"))
        subject_matrix = self.subject_encoder.fit_transform(course_catalog[["subject"]])
        difficulty_values = self.difficulty_scaler.fit_transform(
            course_catalog[["difficulty_level"]]
        )
        difficulty_matrix = csr_matrix(difficulty_values)

        feature_matrix = hstack(
            [tag_matrix, subject_matrix, difficulty_matrix],
            format="csr",
        )
        course_id_to_index = {
            course_id: idx for idx, course_id in enumerate(course_catalog["course_id"])
        }

        self._is_fitted = True
        return CourseFeatureArtifacts(
            course_catalog=course_catalog,
            feature_matrix=feature_matrix,
            feature_names=self._get_feature_names(),
            course_id_to_index=course_id_to_index,
        )


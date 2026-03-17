"""Content-based recommendation engine using cosine similarity."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity


class ContentBasedRecommender:
    """Recommend unseen courses by comparing course feature vectors."""

    def __init__(self, course_catalog: pd.DataFrame, feature_matrix: csr_matrix) -> None:
        if len(course_catalog) != feature_matrix.shape[0]:
            raise ValueError(
                "Course catalog length must match feature matrix row count. "
                f"Got catalog={len(course_catalog)}, matrix_rows={feature_matrix.shape[0]}"
            )

        self.course_catalog = course_catalog.reset_index(drop=True).copy()
        self.feature_matrix = feature_matrix
        self.course_ids = self.course_catalog["course_id"].tolist()
        self.course_id_to_index = {course_id: idx for idx, course_id in enumerate(self.course_ids)}
        self.similarity_matrix = cosine_similarity(self.feature_matrix)

    def _get_student_history(self, interactions_df: pd.DataFrame, student_id: str) -> pd.DataFrame:
        """Return all interactions for a target student."""
        return interactions_df[interactions_df["student_id"] == student_id].copy()

    def _empty_recommendation_frame(self) -> pd.DataFrame:
        """Return an empty recommendation schema."""
        return pd.DataFrame(
            columns=[
                "course_id",
                "course_name",
                "subject",
                "difficulty_level",
                "course_tags",
                "similarity_score",
            ]
        )

    def recommend_courses(
        self,
        student_id: str,
        interactions_df: pd.DataFrame,
        top_n: int = 5,
        subject_filter: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Recommend top-N unseen courses for a student.

        Scoring:
            - For each completed course, take similarity row
            - Weight row by engagement (quiz, completion, rating)
            - Aggregate weighted similarity and remove completed items
        """
        student_history = self._get_student_history(interactions_df, student_id)
        if student_history.empty:
            return self._empty_recommendation_frame()

        score_vector = np.zeros(len(self.course_catalog), dtype=float)
        total_weight = 0.0
        completed_courses = set(student_history["course_id"].tolist())

        for row in student_history.itertuples(index=False):
            course_index = self.course_id_to_index.get(row.course_id)
            if course_index is None:
                continue

            engagement_weight = (
                0.5 * (float(row.completion_percentage) / 100.0)
                + 0.3 * (float(row.quiz_score) / 100.0)
                + 0.2 * (float(row.rating) / 5.0)
            )
            engagement_weight = max(engagement_weight, 0.05)

            score_vector += self.similarity_matrix[course_index] * engagement_weight
            total_weight += engagement_weight

        if total_weight > 0:
            score_vector /= total_weight

        recommendations = self.course_catalog.copy()
        recommendations["similarity_score"] = score_vector
        recommendations = recommendations[
            ~recommendations["course_id"].isin(completed_courses)
        ].copy()

        if subject_filter and subject_filter.lower() != "all":
            recommendations = recommendations[
                recommendations["subject"].str.lower() == subject_filter.lower()
            ]

        recommendations = recommendations.sort_values(
            by=["similarity_score", "difficulty_level"],
            ascending=[False, True],
        )

        return recommendations.head(top_n).reset_index(drop=True)

    def get_similar_courses(self, course_id: str, top_n: int = 5) -> pd.DataFrame:
        """Return top courses most similar to the selected course."""
        if course_id not in self.course_id_to_index:
            return self._empty_recommendation_frame()

        source_idx = self.course_id_to_index[course_id]
        scores = self.similarity_matrix[source_idx]

        similar_df = self.course_catalog.copy()
        similar_df["similarity_score"] = scores
        similar_df = similar_df[similar_df["course_id"] != course_id]
        similar_df = similar_df.sort_values("similarity_score", ascending=False)
        return similar_df.head(top_n).reset_index(drop=True)


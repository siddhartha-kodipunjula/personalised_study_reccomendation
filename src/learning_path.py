"""Learning path generation module for personalized course progression."""

from __future__ import annotations

from typing import Optional

import pandas as pd


class LearningPathGenerator:
    """Generate ordered learning paths based on student level and recommendations."""

    DIFFICULTY_PROGRESSION = {
        "Beginner": [1, 2, 2, 3],
        "Intermediate": [2, 3, 3, 4],
        "Advanced": [3, 4, 4, 5],
    }

    def __init__(self, course_catalog: pd.DataFrame) -> None:
        self.course_catalog = course_catalog.copy()

    @staticmethod
    def _empty_path() -> pd.DataFrame:
        return pd.DataFrame(
            columns=[
                "step",
                "course_id",
                "course_name",
                "subject",
                "difficulty_level",
                "similarity_score",
                "rationale",
            ]
        )

    def generate_learning_path(
        self,
        student_id: str,
        recommendations_df: pd.DataFrame,
        performance_df: pd.DataFrame,
        interactions_df: pd.DataFrame,
        subject_filter: Optional[str] = None,
        path_length: int = 4,
    ) -> pd.DataFrame:
        """Build a sequenced path balancing similarity and progressive difficulty."""
        student_row = performance_df[performance_df["student_id"] == student_id]
        learning_level = (
            student_row.iloc[0]["learning_level"] if not student_row.empty else "Beginner"
        )
        target_difficulties = self.DIFFICULTY_PROGRESSION.get(
            learning_level,
            self.DIFFICULTY_PROGRESSION["Beginner"],
        )[:path_length]

        completed_courses = set(
            interactions_df.loc[
                interactions_df["student_id"] == student_id,
                "course_id",
            ].tolist()
        )

        candidates = recommendations_df.copy()
        if candidates.empty:
            candidates = self.course_catalog.copy()
            candidates["similarity_score"] = 0.0

        if subject_filter and subject_filter.lower() != "all":
            candidates = candidates[
                candidates["subject"].str.lower() == subject_filter.lower()
            ]

        candidates = candidates[
            ~candidates["course_id"].isin(completed_courses)
        ].drop_duplicates(subset=["course_id"])

        if candidates.empty:
            return self._empty_path()

        path_rows = []
        used_courses: set[str] = set()

        for step_number, target_diff in enumerate(target_difficulties, start=1):
            available = candidates[~candidates["course_id"].isin(used_courses)].copy()
            if available.empty:
                break

            available["difficulty_gap"] = (available["difficulty_level"] - target_diff).abs()
            available = available.sort_values(
                by=["difficulty_gap", "similarity_score", "difficulty_level"],
                ascending=[True, False, True],
            )

            chosen = available.iloc[0]
            used_courses.add(chosen["course_id"])

            path_rows.append(
                {
                    "step": step_number,
                    "course_id": chosen["course_id"],
                    "course_name": chosen["course_name"],
                    "subject": chosen["subject"],
                    "difficulty_level": int(chosen["difficulty_level"]),
                    "similarity_score": round(float(chosen["similarity_score"]), 4),
                    "rationale": (
                        f"Chosen for {learning_level.lower()} progression; "
                        f"target difficulty {target_diff}."
                    ),
                }
            )

        return pd.DataFrame(path_rows)


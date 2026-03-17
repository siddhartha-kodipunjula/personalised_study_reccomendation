"""Student performance analysis and learning-level categorization."""

from __future__ import annotations

from typing import Dict

import pandas as pd


class PerformanceAnalyzer:
    """Analyze learning behavior and classify students into skill tiers."""

    @staticmethod
    def _assign_learning_level(row: pd.Series) -> str:
        """Rule-based learning level classification."""
        avg_quiz = row["avg_quiz_score"]
        avg_completion = row["avg_completion_rate"]
        avg_time = row["avg_study_time"]

        if avg_quiz >= 80 and avg_completion >= 75 and avg_time >= 6:
            return "Advanced"
        if avg_quiz >= 65 and avg_completion >= 55:
            return "Intermediate"
        return "Beginner"

    def analyze_student_performance(self, df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate student performance metrics and compute learning level."""
        performance_df = (
            df.groupby("student_id", as_index=False)
            .agg(
                avg_quiz_score=("quiz_score", "mean"),
                avg_completion_rate=("completion_percentage", "mean"),
                avg_study_time=("time_spent_hours", "mean"),
                avg_rating=("rating", "mean"),
                courses_taken=("course_id", "nunique"),
            )
            .sort_values("student_id")
            .reset_index(drop=True)
        )

        performance_df["learning_level"] = performance_df.apply(
            self._assign_learning_level,
            axis=1,
        )
        return performance_df

    def get_student_profile(self, performance_df: pd.DataFrame, student_id: str) -> Dict[str, float | str]:
        """Fetch a single student's summary profile."""
        student_profile = performance_df[performance_df["student_id"] == student_id]
        if student_profile.empty:
            return {}

        row = student_profile.iloc[0]
        return {
            "student_id": row["student_id"],
            "avg_quiz_score": round(float(row["avg_quiz_score"]), 2),
            "avg_completion_rate": round(float(row["avg_completion_rate"]), 2),
            "avg_study_time": round(float(row["avg_study_time"]), 2),
            "avg_rating": round(float(row["avg_rating"]), 2),
            "courses_taken": int(row["courses_taken"]),
            "learning_level": row["learning_level"],
        }


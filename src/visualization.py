"""Visualization utilities for performance and recommendation analytics."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import matplotlib
import pandas as pd
import plotly.express as px
import seaborn as sns

matplotlib.use("Agg")
import matplotlib.pyplot as plt


class VisualizationService:
    """Create and store analytics charts in outputs/charts/."""

    def __init__(self, output_dir: str | Path = "outputs/charts") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        sns.set_theme(style="whitegrid", palette="Blues")

    def plot_student_performance_distribution(self, performance_df: pd.DataFrame) -> Path:
        """Histogram of average quiz scores by learning level."""
        fig, ax = plt.subplots(figsize=(11, 6))
        sns.histplot(
            data=performance_df,
            x="avg_quiz_score",
            hue="learning_level",
            bins=20,
            multiple="stack",
            ax=ax,
        )
        ax.set_title("Student Performance Distribution")
        ax.set_xlabel("Average Quiz Score")
        ax.set_ylabel("Number of Students")

        file_path = self.output_dir / "student_performance_distribution.png"
        fig.tight_layout()
        fig.savefig(file_path, dpi=300)
        plt.close(fig)
        return file_path

    def plot_course_popularity(self, interactions_df: pd.DataFrame, top_n: int = 15) -> Path:
        """Horizontal bar chart for most enrolled courses."""
        popularity = interactions_df["course_name"].value_counts().head(top_n).sort_values()

        fig, ax = plt.subplots(figsize=(12, 7))
        sns.barplot(x=popularity.values, y=popularity.index, ax=ax)
        ax.set_title(f"Top {top_n} Most Popular Courses")
        ax.set_xlabel("Enrollments")
        ax.set_ylabel("Course Name")

        file_path = self.output_dir / "course_popularity.png"
        fig.tight_layout()
        fig.savefig(file_path, dpi=300)
        plt.close(fig)
        return file_path

    def plot_learning_progress_trend(self, interactions_df: pd.DataFrame) -> Path:
        """Interactive trend chart of average quiz and completion across attempts."""
        trend_df = interactions_df.sort_values(["student_id", "course_id"]).copy()
        trend_df["attempt_number"] = trend_df.groupby("student_id").cumcount() + 1
        trend_df = (
            trend_df.groupby("attempt_number", as_index=False)
            .agg(
                avg_quiz_score=("quiz_score", "mean"),
                avg_completion=("completion_percentage", "mean"),
            )
            .sort_values("attempt_number")
        )

        fig = px.line(
            trend_df,
            x="attempt_number",
            y=["avg_quiz_score", "avg_completion"],
            title="Learning Progress Trend",
            labels={"value": "Average Score", "attempt_number": "Course Attempt Number"},
            color_discrete_sequence=["#1f77b4", "#7fb3d5"],
        )
        fig.update_layout(plot_bgcolor="white", paper_bgcolor="white")

        file_path = self.output_dir / "learning_progress_trend.html"
        fig.write_html(str(file_path))
        return file_path

    def plot_recommended_courses_distribution(self, recommendations_df: pd.DataFrame) -> Optional[Path]:
        """Interactive subject distribution for recommended courses."""
        if recommendations_df.empty:
            return None

        distribution = recommendations_df["subject"].value_counts().reset_index()
        distribution.columns = ["subject", "count"]

        fig = px.bar(
            distribution,
            x="subject",
            y="count",
            title="Recommended Courses Distribution by Subject",
            color="subject",
            color_discrete_sequence=px.colors.sequential.Blues_r,
        )
        fig.update_layout(showlegend=False, plot_bgcolor="white", paper_bgcolor="white")

        file_path = self.output_dir / "recommended_courses_distribution.html"
        fig.write_html(str(file_path))
        return file_path

    def plot_course_similarity_heatmap(
        self,
        similarity_matrix,
        course_catalog: pd.DataFrame,
        sample_size: int = 20,
    ) -> Path:
        """Heatmap of pairwise course similarities for a sample of courses."""
        sample_size = min(sample_size, len(course_catalog))
        labels = course_catalog["course_name"].head(sample_size).tolist()
        matrix_slice = similarity_matrix[:sample_size, :sample_size]

        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(
            matrix_slice,
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
            ax=ax,
        )
        ax.set_title("Course Similarity Heatmap")
        ax.tick_params(axis="x", labelrotation=90)
        ax.tick_params(axis="y", labelrotation=0)

        file_path = self.output_dir / "course_similarity_heatmap.png"
        fig.tight_layout()
        fig.savefig(file_path, dpi=300)
        plt.close(fig)
        return file_path

    def generate_all_charts(
        self,
        interactions_df: pd.DataFrame,
        performance_df: pd.DataFrame,
        recommender,
        sample_student_id: Optional[str] = None,
    ) -> Dict[str, str]:
        """Generate all standard analytics charts and return output file paths."""
        chart_paths: Dict[str, str] = {}
        chart_paths["student_performance_distribution"] = str(
            self.plot_student_performance_distribution(performance_df)
        )
        chart_paths["course_popularity"] = str(self.plot_course_popularity(interactions_df))
        chart_paths["learning_progress_trend"] = str(
            self.plot_learning_progress_trend(interactions_df)
        )
        chart_paths["course_similarity_heatmap"] = str(
            self.plot_course_similarity_heatmap(
                similarity_matrix=recommender.similarity_matrix,
                course_catalog=recommender.course_catalog,
            )
        )

        if sample_student_id:
            recommendations_df = recommender.recommend_courses(
                student_id=sample_student_id,
                interactions_df=interactions_df,
                top_n=15,
            )
            recommended_distribution_path = self.plot_recommended_courses_distribution(
                recommendations_df
            )
            if recommended_distribution_path is not None:
                chart_paths["recommended_courses_distribution"] = str(
                    recommended_distribution_path
                )

        return chart_paths

"""Data loading utilities for the Personalized Learning Recommendation System."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd

REQUIRED_COLUMNS = [
    "student_id",
    "course_id",
    "course_name",
    "subject",
    "difficulty_level",
    "completion_percentage",
    "quiz_score",
    "time_spent_hours",
    "rating",
    "course_tags",
]


def validate_dataset(df: pd.DataFrame) -> None:
    """Validate that the dataset includes all expected columns."""
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {missing_columns}. "
            f"Expected columns: {REQUIRED_COLUMNS}"
        )


def load_dataset(file_path: str | Path) -> pd.DataFrame:
    """Load student learning data from a CSV file."""
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {file_path}")

    df = pd.read_csv(file_path)
    validate_dataset(df)
    return df


def inspect_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Provide a quick inspection report used in analysis and dashboard diagnostics.

    Returns:
        Dictionary with shape, columns, dtypes, missing values and summary stats.
    """
    validate_dataset(df)
    inspection_report = {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isna().sum().to_dict(),
        "summary_statistics": df.describe(include="all").transpose(),
    }
    return inspection_report


def get_course_catalog(df: pd.DataFrame) -> pd.DataFrame:
    """Extract one unique row per course for feature engineering."""
    catalog_columns = [
        "course_id",
        "course_name",
        "subject",
        "difficulty_level",
        "course_tags",
    ]
    validate_dataset(df)
    course_catalog = (
        df[catalog_columns]
        .drop_duplicates(subset=["course_id"])
        .sort_values("course_id")
        .reset_index(drop=True)
    )
    return course_catalog


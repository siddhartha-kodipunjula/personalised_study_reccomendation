"""Streamlit dashboard for AI Personalized Learning Recommendation System."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from data_loader import load_dataset
from feature_engineering import CourseFeatureEngineer
from learning_path import LearningPathGenerator
from performance_analysis import PerformanceAnalyzer
from preprocessing import DataPreprocessor
from recommendation_engine import ContentBasedRecommender

PRIMARY_BLUE = "#1f77b4"
SECONDARY_GRAY = "#f4f6f8"

st.set_page_config(
    page_title="AI Personalized Learning Recommendation System",
    layout="wide",
)

st.markdown(
    f"""
    <style>
        .main .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }}
        [data-testid="stSidebar"] {{
            background-color: {SECONDARY_GRAY};
        }}
        h1, h2, h3 {{
            color: {PRIMARY_BLUE};
        }}
        .section-header {{
            font-weight: 700;
            margin-top: 0.5rem;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_clean_data() -> pd.DataFrame:
    """Load raw data and run preprocessing."""
    dataset_path = PROJECT_ROOT / "data" / "student_learning_data.csv"
    raw_df = load_dataset(dataset_path)
    preprocessor = DataPreprocessor()
    return preprocessor.fit_transform(raw_df)


@st.cache_resource(show_spinner=False)
def initialize_pipeline():
    """Build reusable recommendation pipeline artifacts."""
    data = load_clean_data()

    analyzer = PerformanceAnalyzer()
    performance_df = analyzer.analyze_student_performance(data)

    feature_engineer = CourseFeatureEngineer()
    artifacts = feature_engineer.create_course_feature_matrix(data)

    recommender = ContentBasedRecommender(
        course_catalog=artifacts.course_catalog,
        feature_matrix=artifacts.feature_matrix,
    )
    path_generator = LearningPathGenerator(artifacts.course_catalog)

    return data, performance_df, recommender, path_generator, analyzer


data_df, performance_df, recommender, path_generator, analyzer = initialize_pipeline()

st.title("AI Personalized Learning Recommendation System")
st.caption(
    "Personalized course recommendations and learning paths based on student behavior and performance."
)

student_ids = sorted(data_df["student_id"].unique().tolist())
subject_options = ["All"] + sorted(data_df["subject"].unique().tolist())

st.sidebar.header("Filters")
selected_student = st.sidebar.selectbox("Select Student ID", student_ids)
selected_subject = st.sidebar.selectbox("Select Subject Area", subject_options)
subject_filter = None if selected_subject == "All" else selected_subject

student_profile = analyzer.get_student_profile(performance_df, selected_student)
student_history = data_df[data_df["student_id"] == selected_student].copy().reset_index(drop=True)
student_history["attempt_number"] = student_history.index + 1

recommendations_df = recommender.recommend_courses(
    student_id=selected_student,
    interactions_df=data_df,
    top_n=10,
    subject_filter=subject_filter,
)

learning_path_df = path_generator.generate_learning_path(
    student_id=selected_student,
    recommendations_df=recommendations_df,
    performance_df=performance_df,
    interactions_df=data_df,
    subject_filter=subject_filter,
    path_length=4,
)

st.markdown("### Section 1 - Student Profile")
metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
metric_col1.metric("Student ID", student_profile.get("student_id", selected_student))
metric_col2.metric("Average Quiz Score", f"{student_profile.get('avg_quiz_score', 0):.1f}")
metric_col3.metric("Average Completion", f"{student_profile.get('avg_completion_rate', 0):.1f}%")
metric_col4.metric("Learning Level", student_profile.get("learning_level", "Beginner"))

st.markdown("### Section 2 - Performance Analysis")
chart_col1, chart_col2 = st.columns(2)

quiz_trend_fig = px.line(
    student_history,
    x="attempt_number",
    y="quiz_score",
    markers=True,
    title="Quiz Score Trend",
    labels={"attempt_number": "Course Attempt", "quiz_score": "Quiz Score"},
    color_discrete_sequence=[PRIMARY_BLUE],
)
quiz_trend_fig.update_layout(plot_bgcolor="white", paper_bgcolor="white")
chart_col1.plotly_chart(quiz_trend_fig, use_container_width=True)

completion_fig = px.bar(
    student_history,
    x="attempt_number",
    y="completion_percentage",
    title="Completion Percentage by Course Attempt",
    labels={
        "attempt_number": "Course Attempt",
        "completion_percentage": "Completion Percentage",
    },
    color_discrete_sequence=["#7fb3d5"],
)
completion_fig.update_layout(plot_bgcolor="white", paper_bgcolor="white")
chart_col2.plotly_chart(completion_fig, use_container_width=True)

st.markdown("### Section 3 - Recommended Courses")
if recommendations_df.empty:
    st.info("No recommendation candidates are available for the selected filters.")
else:
    display_recommendations = recommendations_df[
        ["course_name", "subject", "difficulty_level", "similarity_score"]
    ].copy()
    display_recommendations["similarity_score"] = display_recommendations[
        "similarity_score"
    ].round(4)

    st.dataframe(display_recommendations, hide_index=True, use_container_width=True)

    recommendation_subject_counts = (
        recommendations_df["subject"]
        .value_counts()
        .reset_index()
        .rename(columns={"index": "subject", "subject": "count"})
    )
    recommendation_subject_counts.columns = ["subject", "count"]

    recommended_distribution_fig = px.bar(
        recommendation_subject_counts,
        x="subject",
        y="count",
        title="Recommended Courses Distribution",
        color="subject",
        color_discrete_sequence=px.colors.sequential.Blues_r,
    )
    recommended_distribution_fig.update_layout(showlegend=False, plot_bgcolor="white")
    st.plotly_chart(recommended_distribution_fig, use_container_width=True)

st.markdown("### Section 4 - Learning Path")
if learning_path_df.empty:
    st.warning("Learning path could not be generated for this student and filter combination.")
else:
    for row in learning_path_df.itertuples(index=False):
        st.markdown(
            f"{row.step}. **{row.course_name}** "
            f"({row.subject}, Difficulty {row.difficulty_level})  \n"
            f"`{row.rationale}`"
        )

st.markdown("### Section 5 - Course Insights")
insight_col1, insight_col2 = st.columns(2)

popular_courses = (
    data_df["course_name"]
    .value_counts()
    .head(10)
    .sort_values()
    .reset_index()
    .rename(columns={"index": "course_name", "course_name": "enrollments"})
)
popular_courses.columns = ["course_name", "enrollments"]
popular_courses_fig = px.bar(
    popular_courses,
    x="enrollments",
    y="course_name",
    orientation="h",
    title="Top 10 Popular Courses",
    color_discrete_sequence=[PRIMARY_BLUE],
)
popular_courses_fig.update_layout(plot_bgcolor="white", paper_bgcolor="white")
insight_col1.plotly_chart(popular_courses_fig, use_container_width=True)

subject_distribution = (
    data_df["subject"].value_counts().reset_index().rename(columns={"index": "subject", "subject": "count"})
)
subject_distribution.columns = ["subject", "count"]
subject_distribution_fig = px.pie(
    subject_distribution,
    values="count",
    names="subject",
    title="Subject Distribution",
    color_discrete_sequence=px.colors.sequential.Blues,
)
subject_distribution_fig.update_layout(paper_bgcolor="white")
insight_col2.plotly_chart(subject_distribution_fig, use_container_width=True)


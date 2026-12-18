
import math
import numbers
import pandas as pd


def validate_number(value, field_name):
    """Check that an input is a valid finite number."""

    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{field_name} must be a valid number.")

    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be a finite number.")

    return value


def validate_integer(value, field_name):
    """Check that an input is a non-negative whole number."""

    value = validate_number(value, field_name)

    if value % 1 != 0:
        raise ValueError(f"{field_name} must be a whole number.")

    return int(value)


def build_features(
    years_experience,
    skills_match_score,
    education_level,
    project_count,
    resume_length,
    github_activity
):
    """
    Validate candidate information and prepare
    the seven features expected by the current model.
    """

    allowed_education_levels = [
        "High School",
        "Bachelors",
        "Masters",
        "PhD"
    ]

    # Validate ranges based on the training dataset
    if not 0 <= years_experience <= 15:
        raise ValueError(
            "Years of experience must be between 0 and 15."
        )

    if not 0.5 <= skills_match_score <= 100:
        raise ValueError(
            "Skills match score must be between 0.5 and 100."
        )

    if not 0 <= project_count <= 25:
        raise ValueError(
            "Project count must be between 0 and 25."
        )

    if not 150 <= resume_length <= 900:
        raise ValueError(
            "Resume length must be between 150 and 900."
        )

    if not 0 <= github_activity <= 837:
        raise ValueError(
            "GitHub activity must be between 0 and 837."
        )

    # Validate ranges
    if years_experience < 0:
        raise ValueError("Years of experience cannot be negative.")

    if not 0 <= skills_match_score <= 100:
        raise ValueError("Skills match score must be between 0 and 100.")

    if project_count < 0:
        raise ValueError("Project count cannot be negative.")

    if resume_length <= 0:
        raise ValueError("Resume length must be greater than zero.")

    if github_activity < 0:
        raise ValueError("GitHub activity cannot be negative.")

    # Validate education category
    if education_level not in allowed_education_levels:
        raise ValueError(
            "Education level must be High School, Bachelors, Masters, or PhD."
        )

    # Calculate derived feature
    projects_per_year_smoothed = (
        project_count / (years_experience + 1)
    )

    # Prepare model input
    candidate_features = pd.DataFrame([{
        "years_experience": years_experience,
        "skills_match_score": skills_match_score,
        "education_level": education_level,
        "project_count": project_count,
        "resume_length": resume_length,
        "github_activity": github_activity,
        "projects_per_year_smoothed": projects_per_year_smoothed
    }])

    return candidate_features

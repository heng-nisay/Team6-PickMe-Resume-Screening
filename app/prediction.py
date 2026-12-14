
import joblib
import pandas as pd
from pathlib import Path


# Find the project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Locate the trained Logistic Regression model
MODEL_PATH = PROJECT_ROOT / "models" / "meytan_logistic_regression.joblib"


# Load the trained model
model = joblib.load(MODEL_PATH)


def predict_candidate(candidate_features):
    """
    Predict whether a candidate is shortlisted.

    Parameters:
        candidate_features: DataFrame containing the
        seven features expected by the trained model.

    Returns:
        A dictionary containing the predicted result
        and the model's estimated probability.
    """

    # Check that the input is a DataFrame
    if not isinstance(candidate_features, pd.DataFrame):
        raise TypeError("Candidate features must be a pandas DataFrame.")

    # Get the features expected by the model
    expected_features = list(model.feature_names_in_)

    # Check that all required features are present
    missing_features = [
        feature for feature in expected_features
        if feature not in candidate_features.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    # Keep features in the correct order
    candidate_features = candidate_features[expected_features]

    # Make prediction
    predicted_class = model.predict(candidate_features)[0]

    # Get the probability for each class
    probabilities = model.predict_proba(candidate_features)[0]

    # Find the probability associated with class 1 (Yes)
    yes_class_index = list(model.classes_).index(1)
    shortlist_probability = probabilities[yes_class_index]

    # Convert numerical prediction into a readable result
    prediction_label = (
        "Yes" if predicted_class == 1 else "No"
    )

    return {
        "prediction": prediction_label,
        "shortlist_probability": float(shortlist_probability)
    }

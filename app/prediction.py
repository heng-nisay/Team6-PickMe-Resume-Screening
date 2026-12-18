
from pathlib import Path
import math
import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_RESULTS_PATH = PROJECT_ROOT / "results" / "model_comparison.csv"

AVAILABLE_MODELS = {
    "Logistic Regression": MODELS_DIR / "meytan_logistic_regression.joblib",
    "Random Forest": MODELS_DIR / "nisay_random_forest.joblib",
    "Decision Tree": MODELS_DIR / "ingi_decision_tree.joblib",
    "Support Vector Machine (SVM)": MODELS_DIR / "yohana_svm.joblib",
    "K-Nearest Neighbors": MODELS_DIR / "sindy_knn.joblib",
    "Gaussian Naive Bayes": MODELS_DIR / "kimhong_gaussian_nb.joblib",
}

DEFAULT_MODEL_NAME = "Logistic Regression"
_MODEL_CACHE = {}


def _load_model_metrics() -> dict[str, dict[str, float]]:
    if not MODEL_RESULTS_PATH.exists():
        return {}

    try:
        comparison = pd.read_csv(
            MODEL_RESULTS_PATH,
            float_precision="round_trip",
        )
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
        return {}

    if "Model" not in comparison.columns:
        return {}

    metric_columns = {
        "accuracy": "Accuracy",
        "test_macro_f1": "Macro F1",
        "cv_macro_f1": "Mean CV Macro F1",
        "roc_auc": "ROC AUC",
    }

    metrics = {}

    for record in comparison.to_dict(orient="records"):
        model_name = record["Model"]

        if model_name not in AVAILABLE_MODELS:
            continue

        model_metrics = {}

        for metric_key, column_name in metric_columns.items():
            if column_name not in record:
                continue

            try:
                value = float(record[column_name])
            except (TypeError, ValueError):
                continue

            if math.isfinite(value):
                model_metrics[metric_key] = value

        if model_metrics:
            metrics[model_name] = model_metrics

    return metrics


MODEL_METRICS = _load_model_metrics()


def get_model_metrics(model_name: str) -> dict[str, float]:
    if model_name not in AVAILABLE_MODELS:
        raise ValueError(f"Unknown model: {model_name}")

    return dict(MODEL_METRICS.get(model_name, {}))


def get_model(model_name=DEFAULT_MODEL_NAME):
    if model_name not in AVAILABLE_MODELS:
        raise ValueError(f"Unknown model: {model_name}")

    if model_name not in _MODEL_CACHE:
        model_path = AVAILABLE_MODELS[model_name]

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model file not found at: {model_path}"
            )

        _MODEL_CACHE[model_name] = joblib.load(model_path)

    return _MODEL_CACHE[model_name]


def _get_model_classes(active_model):
    """Get class labels from an estimator or a pipeline."""
    classes = getattr(active_model, "classes_", None)

    if classes is not None:
        return list(classes)

    # Some pipelines expose classes_ through their final estimator.
    named_steps = getattr(active_model, "named_steps", None)

    if named_steps:
        final_estimator = list(named_steps.values())[-1]
        classes = getattr(final_estimator, "classes_", None)

        if classes is not None:
            return list(classes)

    return []


def _get_shortlist_probability(active_model, ordered_features):
    """Return the probability of class 1, or None if unavailable."""
    if not hasattr(active_model, "predict_proba"):
        return None

    try:
        probabilities = active_model.predict_proba(ordered_features)[0]
        classes = _get_model_classes(active_model)

        if 1 not in classes:
            return None

        positive_index = classes.index(1)
        return float(probabilities[positive_index])

    except (AttributeError, ValueError, IndexError, TypeError):
        return None


def predict_candidate(
    candidate_features,
    model_name=DEFAULT_MODEL_NAME,
    loaded_model=None
):
    active_model = (
        loaded_model
        if loaded_model is not None
        else get_model(model_name)
    )

    if not isinstance(candidate_features, pd.DataFrame):
        raise TypeError(
            "Candidate features must be a pandas DataFrame."
        )

    expected_features = list(
        getattr(
            active_model,
            "feature_names_in_",
            candidate_features.columns
        )
    )

    missing_features = [
        feature
        for feature in expected_features
        if feature not in candidate_features.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    ordered_features = candidate_features[expected_features]

    predicted_class = active_model.predict(ordered_features)[0]

    shortlist_probability = _get_shortlist_probability(
        active_model,
        ordered_features
    )

    return {
        "model": model_name,
        "prediction": "Yes" if predicted_class == 1 else "No",
        "shortlist_probability": shortlist_probability,
    }


def predict_all_models(candidate_features):
    """Run predictions across all six available models."""
    results = []

    for model_name in AVAILABLE_MODELS:
        try:
            results.append(
                predict_candidate(
                    candidate_features,
                    model_name=model_name
                )
            )

        except Exception as exc:
            results.append({
                "model": model_name,
                "prediction": "Error",
                "shortlist_probability": None,
                "error": str(exc),
            })

    return results

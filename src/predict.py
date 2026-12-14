
"""
QueueWise AI
Centralized Prediction Engine

Responsible for:
- Validating prediction inputs
- Maintaining consistent feature ordering
- Generating waiting-time predictions
- Validating model output
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "random_forest_model.pkl"
)

FEATURES = [
    "queue_length",
    "available_counters",
    "avg_service_time",
    "hour",
    "day_of_week",
]


# ==================================================
# 2. MODEL LOADING
# ==================================================

def load_prediction_model(model_path=MODEL_PATH):
    """
    Load the trained Random Forest model.

    Returns:
        Loaded model object.

    Raises:
        FileNotFoundError: If the model file is missing.
        RuntimeError: If the model cannot be loaded.
    """

    model_path = Path(model_path)

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}"
        )

    try:
        return joblib.load(model_path)

    except Exception as exc:
        raise RuntimeError(
            f"Unable to load the trained model: {exc}"
        ) from exc


# ==================================================
# 3. INPUT VALIDATION
# ==================================================

def validate_prediction_inputs(
    queue_length,
    available_counters,
    avg_service_time,
    hour,
    day_of_week,
):
    """
    Validate and normalize the five model inputs.
    """

    try:
        queue_length = int(queue_length)
        available_counters = int(available_counters)
        avg_service_time = float(avg_service_time)
        hour = int(hour)
        day_of_week = int(day_of_week)

    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "Prediction inputs must contain valid numeric values."
        ) from exc

    if queue_length < 1 or queue_length > 50:
        raise ValueError(
            "Queue length must be between 1 and 50."
        )

    if available_counters < 1 or available_counters > 5:
        raise ValueError(
            "Available counters must be between 1 and 5."
        )

    if not np.isfinite(avg_service_time):
        raise ValueError(
            "Average service time must be finite."
        )

    if avg_service_time < 2 or avg_service_time > 10:
        raise ValueError(
            "Average service time must be between 2 and 10 minutes."
        )

    if hour < 8 or hour > 20:
        raise ValueError(
            "Hour must be between 8 and 20."
        )

    if day_of_week < 0 or day_of_week > 6:
        raise ValueError(
            "Day of week must be between 0 and 6."
        )

    return {
        "queue_length": queue_length,
        "available_counters": available_counters,
        "avg_service_time": avg_service_time,
        "hour": hour,
        "day_of_week": day_of_week,
    }


# ==================================================
# 4. DATAFRAME GENERATION
# ==================================================

def prepare_prediction_input(
    queue_length,
    available_counters,
    avg_service_time,
    hour,
    day_of_week,
):
    """
    Prepare a model-compatible Pandas DataFrame.
    """

    values = validate_prediction_inputs(
        queue_length,
        available_counters,
        avg_service_time,
        hour,
        day_of_week,
    )

    return pd.DataFrame(
        [[values[feature] for feature in FEATURES]],
        columns=FEATURES,
    )


# ==================================================
# 5. WAITING-TIME PREDICTION
# ==================================================

def predict_waiting_time(
    model,
    queue_length,
    available_counters,
    avg_service_time,
    hour,
    day_of_week,
):
    """
    Generate one validated waiting-time estimate.

    Returns:
        Non-negative float representing estimated minutes.
    """

    if model is None:
        raise ValueError(
            "Prediction model is unavailable."
        )

    input_data = prepare_prediction_input(
        queue_length,
        available_counters,
        avg_service_time,
        hour,
        day_of_week,
    )

    try:
        predictions = np.asarray(
            model.predict(input_data),
            dtype=float,
        )

    except Exception as exc:
        raise RuntimeError(
            f"Model prediction failed: {exc}"
        ) from exc

    if predictions.size != 1:
        raise RuntimeError(
            "The model did not return exactly one prediction."
        )

    prediction = float(predictions.reshape(-1)[0])

    if not np.isfinite(prediction):
        raise RuntimeError(
            "The model returned an invalid numeric prediction."
        )

    return max(0.0, prediction)

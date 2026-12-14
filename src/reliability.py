"""
QueueWise AI - Prediction Reliability / Model Agreement Analysis

This module compares the estimates produced by the three trained regression
models. It reports model disagreement as a diagnostic; it does NOT calculate
a probability of correctness or a statistically calibrated confidence interval.
"""

from pathlib import Path

import joblib
import numpy as np

from src.predict import prepare_prediction_input


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_FILES = {
    "Linear Regression": PROJECT_ROOT / "models" / "linear_regression_model.pkl",
    "Decision Tree": PROJECT_ROOT / "models" / "decision_tree_model.pkl",
    "Random Forest": PROJECT_ROOT / "models" / "random_forest_model.pkl",
}


def analyze_model_agreement(
    queue_length,
    available_counters,
    avg_service_time,
    hour,
    day_of_week,
):
    """
    Generate predictions from all saved models and summarize their agreement.

    Returns a dictionary containing individual estimates and descriptive
    disagreement statistics. The Random Forest estimate remains the
    production prediction used by QueueWise AI.
    """

    model_input = prepare_prediction_input(
        queue_length=queue_length,
        available_counters=available_counters,
        avg_service_time=avg_service_time,
        hour=hour,
        day_of_week=day_of_week,
    )

    predictions = {}

    for model_name, model_path in MODEL_FILES.items():
        if not model_path.exists():
            raise FileNotFoundError(
                f"{model_name} model was not found: {model_path}"
            )

        try:
            model = joblib.load(model_path)
            raw_prediction = np.asarray(model.predict(model_input)).reshape(-1)

            if raw_prediction.size != 1:
                raise ValueError(
                    f"{model_name} returned {raw_prediction.size} predictions; "
                    "exactly one was expected."
                )

            prediction = float(raw_prediction[0])

            if not np.isfinite(prediction):
                raise ValueError(
                    f"{model_name} returned a non-finite prediction."
                )

            # Waiting time cannot be negative.
            predictions[model_name] = max(0.0, prediction)

        except Exception as exc:
            raise RuntimeError(
                f"Could not generate the {model_name} estimate: {exc}"
            ) from exc

    values = np.asarray(list(predictions.values()), dtype=float)

    prediction_min = float(np.min(values))
    prediction_max = float(np.max(values))
    prediction_mean = float(np.mean(values))
    prediction_median = float(np.median(values))
    prediction_range = prediction_max - prediction_min
    prediction_std = float(np.std(values, ddof=0))

    # Relative spread is descriptive only. If the mean is zero, report
    # zero only when all models also predict zero; otherwise leave undefined.
    if prediction_mean > 0:
        relative_spread_pct = (prediction_range / prediction_mean) * 100.0
    elif prediction_range == 0:
        relative_spread_pct = 0.0
    else:
        relative_spread_pct = None

    return {
        "model_predictions": predictions,
        "random_forest_prediction": predictions["Random Forest"],
        "average_prediction": prediction_mean,
        "median_prediction": prediction_median,
        "minimum_prediction": prediction_min,
        "maximum_prediction": prediction_max,
        "prediction_range": prediction_range,
        "prediction_std": prediction_std,
        "relative_spread_pct": relative_spread_pct,
        "interpretation": (
            "These statistics describe agreement among the three models. "
            "They are not a probability of correctness, a guaranteed error "
            "margin, or a calibrated confidence interval."
        ),
    }

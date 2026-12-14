
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# PROJECT PATHS AND EVALUATION SETTINGS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "data" / "queue_dataset.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"

MODEL_FILES = {
    "Linear Regression": PROJECT_ROOT / "models" / "linear_regression_model.pkl",
    "Decision Tree": PROJECT_ROOT / "models" / "decision_tree_model.pkl",
    "Random Forest": PROJECT_ROOT / "models" / "random_forest_model.pkl",
}

TEST_SIZE = 0.20
RANDOM_STATE = 42
CV_FOLDS = 5


def evaluate_all_models():
    """Evaluate saved models on a holdout set and with 5-fold cross-validation."""

    print("=" * 68)
    print("             QUEUEWISE AI MODEL EVALUATION")
    print("=" * 68)

    # --------------------------------------------------------
    # 1. LOAD AND VALIDATE DATASET
    # --------------------------------------------------------

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}\n"
            "Make sure data/queue_dataset.csv exists."
        )

    data = pd.read_csv(DATASET_PATH)

    if "waiting_time" not in data.columns:
        raise ValueError("Dataset must contain a 'waiting_time' target column.")

    if data.empty:
        raise ValueError("The dataset is empty.")

    if data.isnull().any().any():
        raise ValueError(
            "The dataset contains missing values. Clean the dataset before evaluation."
        )

    X = data.drop(columns=["waiting_time"])
    y = data["waiting_time"]

    if len(data) < CV_FOLDS:
        raise ValueError(
            f"At least {CV_FOLDS} dataset rows are required for "
            f"{CV_FOLDS}-fold cross-validation."
        )

    # Keep the same holdout split used by the original evaluation script.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    # Cross-validation uses shuffled folds for repeatable results.
    cv_strategy = KFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    scoring = {
        "mae": "neg_mean_absolute_error",
        "mse": "neg_mean_squared_error",
        "r2": "r2",
    }

    holdout_results = []
    cv_results = []

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\nDataset rows: {len(data)}")
    print(f"Training rows (holdout evaluation): {len(X_train)}")
    print(f"Testing rows (holdout evaluation): {len(X_test)}")
    print(f"Cross-validation: {CV_FOLDS}-fold")
    print("\nEvaluating models...\n")

    # --------------------------------------------------------
    # 2. EVALUATE EACH SAVED MODEL
    # --------------------------------------------------------

    for model_name, model_path in MODEL_FILES.items():

        print(f"Processing: {model_name}")

        if not model_path.exists():
            raise FileNotFoundError(
                f"Trained model file not found: {model_path}\n"
                "Train the models before running evaluation."
            )

        # Load the saved model and evaluate its existing predictions
        # on the same holdout split as the original script.
        saved_model = joblib.load(model_path)
        holdout_predictions = saved_model.predict(X_test)

        holdout_mae = mean_absolute_error(y_test, holdout_predictions)
        holdout_rmse = np.sqrt(
            mean_squared_error(y_test, holdout_predictions)
        )
        holdout_r2 = r2_score(y_test, holdout_predictions)

        holdout_results.append(
            {
                "Model": model_name,
                "MAE": round(float(holdout_mae), 2),
                "RMSE": round(float(holdout_rmse), 2),
                "R2 Score": round(float(holdout_r2), 4),
            }
        )

        # cross_validate clones the estimator and fits a fresh copy
        # on each training fold. It does not overwrite the saved model.
        fold_scores = cross_validate(
            saved_model,
            X,
            y,
            cv=cv_strategy,
            scoring=scoring,
            return_train_score=False,
            error_score="raise",
        )

        fold_mae = -fold_scores["test_mae"]
        fold_rmse = np.sqrt(-fold_scores["test_mse"])
        fold_r2 = fold_scores["test_r2"]

        cv_results.append(
            {
                "Model": model_name,
                "CV Folds": CV_FOLDS,
                "CV MAE Mean": round(float(np.mean(fold_mae)), 2),
                "CV MAE Std": round(float(np.std(fold_mae, ddof=1)), 2),
                "CV RMSE Mean": round(float(np.mean(fold_rmse)), 2),
                "CV RMSE Std": round(float(np.std(fold_rmse, ddof=1)), 2),
                "CV R2 Mean": round(float(np.mean(fold_r2)), 4),
                "CV R2 Std": round(float(np.std(fold_r2, ddof=1)), 4),
            }
        )

        print(
            f"  Holdout MAE: {holdout_mae:.2f} | "
            f"CV MAE: {np.mean(fold_mae):.2f} ± {np.std(fold_mae, ddof=1):.2f}"
        )

    # --------------------------------------------------------
    # 3. CREATE REPORTS
    # --------------------------------------------------------

    holdout_df = pd.DataFrame(holdout_results)
    cv_df = pd.DataFrame(cv_results)

    combined_df = pd.merge(
        holdout_df,
        cv_df,
        on="Model",
        how="inner",
    )

    print("\n" + "=" * 68)
    print("HOLDOUT TEST-SET COMPARISON")
    print("=" * 68)
    print(holdout_df.to_string(index=False))

    print("\n" + "=" * 68)
    print(f"{CV_FOLDS}-FOLD CROSS-VALIDATION COMPARISON")
    print("=" * 68)
    print(cv_df.to_string(index=False))

    # Preserve the original report filename and its original columns,
    # while adding cross-validation metrics to the same report.
    combined_report_path = REPORTS_DIR / "model_comparison.csv"
    cv_report_path = REPORTS_DIR / "cross_validation_results.csv"

    combined_df.to_csv(combined_report_path, index=False)
    cv_df.to_csv(cv_report_path, index=False)

    # Select the best model using the lowest mean cross-validation MAE.
    best_model = cv_df.loc[cv_df["CV MAE Mean"].idxmin()]

    print("\n" + "=" * 68)
    print("BEST MODEL BASED ON MEAN CROSS-VALIDATION MAE")
    print("=" * 68)
    print(best_model["Model"])
    print(f"Mean CV MAE: {best_model['CV MAE Mean']} minutes")
    print(f"MAE standard deviation: {best_model['CV MAE Std']} minutes")

    print("\nREPORTS SAVED SUCCESSFULLY:")
    print(f"Combined comparison: {combined_report_path}")
    print(f"Cross-validation:    {cv_report_path}")

    print("\nMODEL EVALUATION COMPLETED SUCCESSFULLY!")
    print(
        "\nNote: These results use a synthetic dataset. "
        "They measure performance on this generated data and do not "
        "establish real-world prediction accuracy."
    )

    return combined_df, cv_df


if __name__ == "__main__":
    evaluate_all_models()

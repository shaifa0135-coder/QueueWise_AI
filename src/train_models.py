

import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate_model(model, X_test, y_test, model_name):

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    print("\n" + "=" * 45)
    print(model_name)
    print("=" * 45)

    print("MAE:", round(mae, 2), "minutes")
    print("RMSE:", round(rmse, 2), "minutes")
    print("R2 Score:", round(r2, 4))

    print("\nSample Predictions:")

    for actual, predicted in zip(y_test.iloc[:5], predictions[:5]):
        print(
            "Actual:", round(actual, 2),
            "| Predicted:", round(predicted, 2)
        )

    return mae, rmse, r2


def train_models():

    # Load dataset
    data = pd.read_csv("data/queue_dataset.csv")

    X = data.drop("waiting_time", axis=1)
    y = data["waiting_time"]

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    os.makedirs("models", exist_ok=True)

    # Model 1: Linear Regression
    linear_model = LinearRegression()
    linear_model.fit(X_train, y_train)

    linear_results = evaluate_model(
        linear_model, X_test, y_test, "LINEAR REGRESSION"
    )

    joblib.dump(
        linear_model,
        "models/linear_regression_model.pkl"
    )

    # Model 2: Decision Tree Regression
    tree_model = DecisionTreeRegressor(
        max_depth=5,
        random_state=42
    )

    tree_model.fit(X_train, y_train)

    tree_results = evaluate_model(
        tree_model, X_test, y_test, "DECISION TREE REGRESSION"
    )

    joblib.dump(
        tree_model,
        "models/decision_tree_model.pkl"
    )

    # Model 3: Random Forest Regression
    forest_model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        random_state=42
    )

    forest_model.fit(X_train, y_train)

    forest_results = evaluate_model(
        forest_model, X_test, y_test, "RANDOM FOREST REGRESSION"
    )

    joblib.dump(
        forest_model,
        "models/random_forest_model.pkl"
    )

    # Compare all models
    print("\n" + "=" * 45)
    print("         MODEL COMPARISON")
    print("=" * 45)

    print("Linear Regression MAE:", round(linear_results[0], 2))
    print("Decision Tree MAE:", round(tree_results[0], 2))
    print("Random Forest MAE:", round(forest_results[0], 2))

    print("\nAll three models trained and saved successfully!")


if __name__ == "__main__":
    train_models()

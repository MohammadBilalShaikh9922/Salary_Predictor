
"""
SalaryIQ - Model Benchmarking Module

Compares multiple regression algorithms using:
- A consistent train/test split
- 5-fold cross-validation
- MAE, RMSE and R² metrics

Designed for the small Salary_Data.csv dataset.
"""

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import (
    KFold,
    cross_validate,
    train_test_split
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def get_models():
    """Return the regression algorithms available for comparison."""

    return {
        "Linear Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression())
        ]),

        "Polynomial Regression": Pipeline([
            ("polynomial", PolynomialFeatures(degree=2, include_bias=False)),
            ("scaler", StandardScaler()),
            ("model", LinearRegression())
        ]),

        "Decision Tree": DecisionTreeRegressor(
            max_depth=3,
            min_samples_leaf=3,
            random_state=42
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=3,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
    }


def compare_models(dataset):
    """
    Compare all models using cross-validation and a held-out test set.

    Returns:
        results: DataFrame containing model performance metrics.
        fitted_models: Dictionary of models fitted on training data.
        test_data: Dictionary containing actual and predicted test values.
    """

    required_columns = {"YearsExperience", "Salary"}

    if not required_columns.issubset(dataset.columns):
        raise ValueError(
            "Dataset must contain YearsExperience and Salary columns."
        )

    clean_data = dataset[
        ["YearsExperience", "Salary"]
    ].dropna().copy()

    if len(clean_data) < 10:
        raise ValueError(
            "At least 10 valid records are required for model comparison."
        )

    X = clean_data[["YearsExperience"]]
    y = clean_data["Salary"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=0
    )

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scoring = {
        "mae": "neg_mean_absolute_error",
        "r2": "r2"
    }

    results = []
    fitted_models = {}
    test_data = {}

    for model_name, model in get_models().items():

        cv_scores = cross_validate(
            clone(model),
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1
        )

        fitted_model = clone(model)
        fitted_model.fit(X_train, y_train)

        predictions = fitted_model.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        test_r2 = r2_score(y_test, predictions)

        results.append({
            "Model": model_name,
            "CV MAE": -float(np.mean(cv_scores["test_mae"])),
            "CV R²": float(np.mean(cv_scores["test_r2"])),
            "Test MAE": float(mae),
            "Test RMSE": float(rmse),
            "Test R²": float(test_r2)
        })

        fitted_models[model_name] = fitted_model

        test_data[model_name] = pd.DataFrame({
            "Actual Salary": y_test.to_numpy(),
            "Predicted Salary": predictions
        })

    results_df = pd.DataFrame(results)

    # Rank models by cross-validation MAE.
    results_df = results_df.sort_values(
        by="CV MAE",
        ascending=True
    ).reset_index(drop=True)

    return results_df, fitted_models, test_data


"""
SalaryIQ - Advanced Multi-Feature Model Benchmarking

Compares four regression algorithms using:
- Automatic numerical and categorical preprocessing
- 5-fold cross-validation
- Consistent train/test split
- MAE, RMSE and R² evaluation

Supports both the original and expanded datasets.
"""

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    RandomForestRegressor
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import (
    KFold,
    cross_validate,
    train_test_split
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)
from sklearn.tree import DecisionTreeRegressor


# =========================================================
# FEATURE CONFIGURATION
# =========================================================

PREFERRED_FEATURES = [
    "YearsExperience",
    "EducationLevel",
    "JobRole",
    "Industry",
    "Location",
    "CompanySize",
    "PrimarySkill"
]


# =========================================================
# PREPROCESSING
# =========================================================

def build_preprocessor(numeric_features, categorical_features):

    transformers = []

    if numeric_features:

        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        transformers.append((
            "numeric",
            numeric_pipeline,
            numeric_features
        ))

    if categorical_features:

        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
            )
        ])

        transformers.append((
            "categorical",
            categorical_pipeline,
            categorical_features
        ))

    return ColumnTransformer(transformers)


# =========================================================
# MODEL DEFINITIONS
# =========================================================

def get_models(numeric_features, categorical_features):

    def create_pipeline(regressor):

        return Pipeline([
            (
                "preprocessing",
                build_preprocessor(
                    numeric_features,
                    categorical_features
                )
            ),
            ("regressor", regressor)
        ])

    return {

        "Linear Regression": create_pipeline(
            LinearRegression()
        ),

        "Decision Tree": create_pipeline(
            DecisionTreeRegressor(
                max_depth=12,
                min_samples_leaf=3,
                random_state=42
            )
        ),

        "Random Forest": create_pipeline(
            RandomForestRegressor(
                n_estimators=200,
                max_depth=18,
                min_samples_split=4,
                min_samples_leaf=2,
                max_features=0.9,
                random_state=42,
                n_jobs=1
            )
        ),

        "Extra Trees": create_pipeline(
            ExtraTreesRegressor(
                n_estimators=200,
                max_depth=18,
                min_samples_split=4,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=1
            )
        )
    }


# =========================================================
# MODEL COMPARISON
# =========================================================

def compare_models(dataset):

    required_columns = {"Salary", "YearsExperience"}

    if not required_columns.issubset(dataset.columns):
        raise ValueError(
            "Dataset must contain Salary and YearsExperience."
        )

    clean_data = dataset.copy()

    clean_data["Salary"] = pd.to_numeric(
        clean_data["Salary"],
        errors="coerce"
    )

    clean_data["YearsExperience"] = pd.to_numeric(
        clean_data["YearsExperience"],
        errors="coerce"
    )

    clean_data = clean_data.dropna(
        subset=["Salary", "YearsExperience"]
    )

    if len(clean_data) < 20:
        raise ValueError(
            "At least 20 valid records are required."
        )

    # Use every available supported feature.
    feature_columns = [
        column
        for column in PREFERRED_FEATURES
        if column in clean_data.columns
    ]

    if not feature_columns:
        raise ValueError("No valid model input features were found.")

    X = clean_data[feature_columns].copy()
    y = clean_data["Salary"].copy()

    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = [
        column
        for column in X.columns
        if column not in numeric_features
    ]

    for column in categorical_features:
        X[column] = X[column].fillna("Unknown").astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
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

    models = get_models(
        numeric_features,
        categorical_features
    )

    results = []
    fitted_models = {}
    test_data = {}

    for model_name, model in models.items():

        cv_scores = cross_validate(
            clone(model),
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            error_score="raise"
        )

        fitted_model = clone(model)

        fitted_model.fit(
            X_train,
            y_train
        )

        predictions = fitted_model.predict(X_test)

        mae = mean_absolute_error(
            y_test,
            predictions
        )

        rmse = np.sqrt(
            mean_squared_error(
                y_test,
                predictions
            )
        )

        test_r2 = r2_score(
            y_test,
            predictions
        )

        results.append({
            "Model": model_name,
            "CV MAE": float(-np.mean(cv_scores["test_mae"])),
            "CV R²": float(np.mean(cv_scores["test_r2"])),
            "Test MAE": float(mae),
            "Test RMSE": float(rmse),
            "Test R²": float(test_r2)
        })

        fitted_models[model_name] = fitted_model

        test_data[model_name] = pd.DataFrame({
            "Actual Salary": y_test.to_numpy(),
            "Predicted Salary": predictions
        }).reset_index(drop=True)

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="CV MAE",
        ascending=True
    ).reset_index(drop=True)

    return results_df, fitted_models, test_data

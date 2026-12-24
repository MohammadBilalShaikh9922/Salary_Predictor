
"""
SalaryIQ - Multi-Feature Machine Learning Pipeline

Trains a salary prediction model using:
- Years of Experience
- Education Level
- Job Role
- Industry
- Location
- Company Size
- Primary Skill

Dataset salaries are annual INR values.
The dataset is synthetic educational data.
"""

from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)


# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "Salary_Data.csv"

NUMERIC_FEATURES = [
    "YearsExperience"
]

CATEGORICAL_FEATURES = [
    "EducationLevel",
    "JobRole",
    "Industry",
    "Location",
    "CompanySize",
    "PrimarySkill"
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

TARGET_COLUMN = "Salary"


# =========================================================
# LOAD AND VALIDATE DATASET
# =========================================================

def load_salary_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    dataset = pd.read_csv(DATA_PATH)

    required_columns = set(
        FEATURE_COLUMNS + [TARGET_COLUMN]
    )

    missing_columns = required_columns - set(dataset.columns)

    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    dataset = dataset[
        FEATURE_COLUMNS + [TARGET_COLUMN]
    ].copy()

    dataset["YearsExperience"] = pd.to_numeric(
        dataset["YearsExperience"],
        errors="coerce"
    )

    dataset[TARGET_COLUMN] = pd.to_numeric(
        dataset[TARGET_COLUMN],
        errors="coerce"
    )

    dataset = dataset.dropna(
        subset=["YearsExperience", TARGET_COLUMN]
    )

    if len(dataset) < 20:
        raise ValueError(
            "At least 20 valid salary records are required."
        )

    if (dataset[TARGET_COLUMN] <= 0).any():
        raise ValueError(
            "Salary values must be greater than zero."
        )

    for column in CATEGORICAL_FEATURES:
        dataset[column] = (
            dataset[column]
            .fillna("Unknown")
            .astype(str)
        )

    return dataset.reset_index(drop=True)


# =========================================================
# BUILD MACHINE LEARNING PIPELINE
# =========================================================

def build_salary_pipeline():

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )
    ])

    preprocessing = ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            NUMERIC_FEATURES
        ),
        (
            "categorical",
            categorical_pipeline,
            CATEGORICAL_FEATURES
        )
    ])

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=18,
        min_samples_split=4,
        min_samples_leaf=2,
        max_features=0.9,
        random_state=42,
        n_jobs=-1
    )

    pipeline = Pipeline([
        ("preprocessing", preprocessing),
        ("regressor", model)
    ])

    return pipeline


# =========================================================
# TRAIN AND EVALUATE MODEL
# =========================================================

def train_salary_model(dataset=None):

    if dataset is None:
        dataset = load_salary_dataset()

    X = dataset[FEATURE_COLUMNS].copy()
    y = dataset[TARGET_COLUMN].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    pipeline = build_salary_pipeline()

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    metrics = {
        "MAE": float(
            mean_absolute_error(y_test, predictions)
        ),
        "RMSE": float(
            mean_squared_error(y_test, predictions) ** 0.5
        ),
        "R2": float(
            r2_score(y_test, predictions)
        ),
        "Training Records": int(len(X_train)),
        "Testing Records": int(len(X_test))
    }

    comparison = pd.DataFrame({
        "Actual Salary": y_test.to_numpy(),
        "Predicted Salary": predictions
    }).reset_index(drop=True)

    return pipeline, metrics, comparison


# =========================================================
# PREDICTION HELPER
# =========================================================

def predict_salary(model, input_data):

    missing_features = (
        set(FEATURE_COLUMNS) - set(input_data.columns)
    )

    if missing_features:
        raise ValueError(
            "Missing prediction features: "
            + ", ".join(sorted(missing_features))
        )

    input_data = input_data[FEATURE_COLUMNS].copy()

    prediction = model.predict(input_data)

    return float(prediction[0])

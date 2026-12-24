
"""
SalaryIQ - Advanced Interactive Model Comparison Dashboard.

Features:
- Four regression algorithms
- Automatic dataset-change detection
- Cross-validation and test-set comparisons
- Actual vs predicted salary inspection
- CSV export of benchmark results
"""

import hashlib

import pandas as pd
import streamlit as st

from model_benchmark import compare_models


# =========================================================
# SESSION STATE KEYS
# =========================================================

RESULTS_KEY = "salaryiq_benchmark_results"
MODELS_KEY = "salaryiq_benchmark_models"
TEST_DATA_KEY = "salaryiq_benchmark_test_data"
FINGERPRINT_KEY = "salaryiq_benchmark_dataset_fingerprint"


# =========================================================
# DATASET VERSION DETECTION
# =========================================================

def get_dataset_fingerprint(dataset):
    """Create a fingerprint to detect changes in the dataset."""

    dataset_bytes = dataset.to_csv(
        index=False
    ).encode("utf-8")

    return hashlib.sha256(dataset_bytes).hexdigest()


def clear_benchmark_results():
    """Remove previously saved benchmark results."""

    for key in [
        RESULTS_KEY,
        MODELS_KEY,
        TEST_DATA_KEY,
        FINGERPRINT_KEY
    ]:
        st.session_state.pop(key, None)


# =========================================================
# MAIN COMPARISON DASHBOARD
# =========================================================

def render_model_comparison(dataset):

    st.markdown("## 🤖 Machine Learning Model Lab")

    st.write(
        "Compare four regression algorithms using multiple "
        "professional and career-related salary factors."
    )

    st.info(
        "Each algorithm uses the same training and testing split. "
        "Performance is evaluated with 5-fold cross-validation "
        "and a separate test set."
    )

    current_fingerprint = get_dataset_fingerprint(dataset)

    # Detect whether the dataset has changed since the last benchmark.
    saved_fingerprint = st.session_state.get(FINGERPRINT_KEY)

    if (
        saved_fingerprint is not None
        and saved_fingerprint != current_fingerprint
    ):
        clear_benchmark_results()

        st.warning(
            "The dataset has changed. Previous benchmark results "
            "were cleared. Run a new benchmark to evaluate the "
            "updated dataset."
        )

    # Verify that all required results exist.
    has_results = all(
        key in st.session_state
        for key in [
            RESULTS_KEY,
            MODELS_KEY,
            TEST_DATA_KEY
        ]
    )

    # =====================================================
    # AVAILABLE ALGORITHMS
    # =====================================================

    st.markdown("### Algorithms Available")

    algorithms = [
        (
            "Linear Regression",
            "A simple baseline model that learns linear relationships."
        ),
        (
            "Decision Tree",
            "Learns non-linear patterns using decision rules."
        ),
        (
            "Random Forest",
            "Combines multiple decision trees to improve prediction stability."
        ),
        (
            "Extra Trees",
            "Uses randomized decision trees to capture complex patterns."
        )
    ]

    algorithm_columns = st.columns(2)

    for index, (name, description) in enumerate(algorithms):

        with algorithm_columns[index % 2]:
            st.markdown(f"**{name}**")
            st.caption(description)

    st.markdown("---")

    # =====================================================
    # RUN BENCHMARK
    # =====================================================

    button_label = (
        "🔄 Run Benchmark Again"
        if has_results
        else "🚀 Run Model Benchmark"
    )

    run_benchmark = st.button(
        button_label,
        type="primary",
        use_container_width=True
    )

    if run_benchmark:

        with st.spinner(
            "Training and evaluating all four models. Please wait..."
        ):

            try:
                results, fitted_models, test_data = compare_models(
                    dataset
                )

                st.session_state[RESULTS_KEY] = results
                st.session_state[MODELS_KEY] = fitted_models
                st.session_state[TEST_DATA_KEY] = test_data
                st.session_state[FINGERPRINT_KEY] = current_fingerprint

                st.success(
                    "All four models were benchmarked successfully!"
                )

                has_results = True

            except Exception as error:
                st.error(
                    f"Model benchmarking failed: {error}"
                )
                return

    # =====================================================
    # EMPTY STATE
    # =====================================================

    if not has_results:

        st.info(
            "Click Run Model Benchmark to train and compare "
            "the four available regression algorithms."
        )

        return

    # =====================================================
    # RETRIEVE BENCHMARK RESULTS
    # =====================================================

    results = st.session_state[RESULTS_KEY]
    fitted_models = st.session_state[MODELS_KEY]
    test_data = st.session_state[TEST_DATA_KEY]

    if results.empty:
        st.warning("No benchmark results are available.")
        return

    best_row = results.iloc[0]
    best_model_name = best_row["Model"]

    st.success(
        f"Best model in this experiment: {best_model_name}"
    )

    st.caption(
        "The selected model has the lowest cross-validation MAE "
        "in this benchmark. This does not guarantee better "
        "performance on future real-world data."
    )

    # =====================================================
    # PERFORMANCE OVERVIEW
    # =====================================================

    st.markdown("---")
    st.markdown("### Performance Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Best Performing Model",
        best_model_name
    )

    col2.metric(
        "Cross-validation MAE",
        f"₹{best_row['CV MAE']:,.2f}"
    )

    col3.metric(
        "Test RMSE",
        f"₹{best_row['Test RMSE']:,.2f}"
    )

    # =====================================================
    # COMPLETE COMPARISON TABLE
    # =====================================================

    st.markdown("---")
    st.markdown("### Complete Model Comparison")

    display_results = results.copy()

    numeric_columns = display_results.select_dtypes(
        include="number"
    ).columns

    display_results[numeric_columns] = (
        display_results[numeric_columns].round(4)
    )

    st.dataframe(
        display_results,
        use_container_width=True,
        hide_index=True
    )

    csv_data = results.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "📥 Download Model Comparison CSV",
        data=csv_data,
        file_name="salaryiq_model_comparison.csv",
        mime="text/csv",
        use_container_width=True
    )

    # =====================================================
    # ERROR COMPARISON
    # =====================================================

    st.markdown("---")
    st.markdown("### Error Comparison")

    error_chart = results.set_index("Model")[
        ["CV MAE", "Test MAE", "Test RMSE"]
    ]

    st.bar_chart(
        error_chart,
        use_container_width=True
    )

    st.caption(
        "Lower MAE and RMSE values generally indicate "
        "smaller prediction errors."
    )

    # =====================================================
    # R2 COMPARISON
    # =====================================================

    st.markdown("---")
    st.markdown("### R² Score Comparison")

    r2_chart = results.set_index("Model")[
        ["CV R²", "Test R²"]
    ]

    st.bar_chart(
        r2_chart,
        use_container_width=True
    )

    st.caption(
        "R² measures how well the model explains variation in "
        "the target. A negative score means the model performed "
        "worse than predicting the test-set mean."
    )

    # =====================================================
    # ACTUAL VS PREDICTED
    # =====================================================

    st.markdown("---")
    st.markdown("### Actual vs Predicted Salary")

    available_models = list(fitted_models.keys())

    selected_model = st.selectbox(
        "Choose a model to inspect",
        options=available_models,
        index=available_models.index(best_model_name)
    )

    comparison = test_data[selected_model].copy()

    comparison.index = range(
        1,
        len(comparison) + 1
    )

    comparison.index.name = "Test Record"

    st.markdown("#### Prediction Details")

    st.dataframe(
        comparison.round(2),
        use_container_width=True
    )

    chart_data = comparison.copy()

    st.markdown("#### Actual vs Predicted Visualization")

    st.line_chart(
        chart_data,
        use_container_width=True
    )

    # =====================================================
    # MODEL SELECTION NOTES
    # =====================================================

    st.markdown("---")
    st.markdown("### Model Selection Notes")

    st.write(
        f"The model with the lowest cross-validation MAE "
        f"in this experiment is **{best_model_name}**."
    )

    st.write(
        f"Its cross-validation MAE is "
        f"₹{best_row['CV MAE']:,.2f}, while its test-set "
        f"MAE is ₹{best_row['Test MAE']:,.2f}."
    )

    st.warning(
        "SalaryIQ currently uses synthetic educational data. "
        "Benchmark scores describe performance on this simulated "
        "dataset and should not be interpreted as verified "
        "real-world salary prediction accuracy."
    )

    # =====================================================
    # RESET BENCHMARK
    # =====================================================

    st.markdown("---")

    if st.button(
        "🗑 Clear Benchmark Results",
        use_container_width=True
    ):
        clear_benchmark_results()
        st.rerun()
s

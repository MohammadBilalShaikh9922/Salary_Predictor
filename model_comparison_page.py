
"""SalaryIQ - Interactive Model Comparison Dashboard."""

import streamlit as st
import pandas as pd

from model_benchmark import compare_models


def render_model_comparison(dataset):

    st.markdown("## 🤖 Machine Learning Model Lab")

    st.write(
        "Compare multiple regression algorithms and examine "
        "their performance on the salary dataset."
    )

    st.info(
        "Models are evaluated using a held-out test set and "
        "5-fold cross-validation on the training data. "
        "The dataset is small, so results should be interpreted cautiously."
    )

    # Check whether benchmark results already exist.
    has_results = (
        "salaryiq_benchmark_results" in st.session_state
        and "salaryiq_benchmark_models" in st.session_state
        and "salaryiq_benchmark_test_data" in st.session_state
    )

    button_label = (
        "🔄 Run Benchmark Again"
        if has_results
        else "🚀 Run Model Benchmark"
    )

    run_benchmark = st.button(
        button_label,
        type="primary"
    )

    # Train models only when the user explicitly clicks the button.
    if run_benchmark:

        with st.spinner("Training and evaluating models..."):

            try:
                results, fitted_models, test_data = compare_models(dataset)

                st.session_state["salaryiq_benchmark_results"] = results
                st.session_state["salaryiq_benchmark_models"] = fitted_models
                st.session_state["salaryiq_benchmark_test_data"] = test_data

                st.success("Model benchmark completed successfully!")

            except Exception as error:
                st.error(f"Model benchmarking failed: {error}")
                return

    # If no benchmark has been run yet, show available algorithms.
    if "salaryiq_benchmark_results" not in st.session_state:

        st.markdown("### Algorithms Available")

        algorithms = [
            ("Linear Regression", "Baseline linear relationship"),
            ("Polynomial Regression", "Captures simple curved relationships"),
            ("Decision Tree", "Learns non-linear decision rules"),
            ("Random Forest", "Combines multiple decision trees")
        ]

        for name, description in algorithms:
            st.markdown(f"**{name}** — {description}")

        st.caption(
            "Select Run Model Benchmark to start the comparison."
        )

        return

    # Retrieve saved results instead of retraining.
    results = st.session_state["salaryiq_benchmark_results"]
    fitted_models = st.session_state["salaryiq_benchmark_models"]
    test_data = st.session_state["salaryiq_benchmark_test_data"]

    best_model_name = results.iloc[0]["Model"]

    st.success(f"Lowest cross-validation MAE: {best_model_name}")

    st.caption(
        "This is the best result by cross-validation MAE, "
        "not a guarantee of future prediction performance."
    )

    st.markdown("---")
    st.markdown("### Performance Overview")

    col1, col2, col3 = st.columns(3)

    best_row = results.iloc[0]

    col1.metric("Selected Model", best_model_name)
    col2.metric(
        "Cross-validation MAE",
        f"{best_row['CV MAE']:,.2f}"
    )
    col3.metric(
        "Test RMSE",
        f"{best_row['Test RMSE']:,.2f}"
    )

    st.markdown("---")
    st.markdown("### Complete Model Comparison")

    display_results = results.copy()

    numeric_columns = display_results.select_dtypes(
        include="number"
    ).columns

    display_results[numeric_columns] = display_results[
        numeric_columns
    ].round(4)

    st.dataframe(
        display_results,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "📥 Download Model Comparison CSV",
        data=results.to_csv(index=False).encode("utf-8"),
        file_name="salaryiq_model_comparison.csv",
        mime="text/csv"
    )

    st.markdown("---")
    st.markdown("### Error Comparison")

    error_chart = results.set_index("Model")[
        ["CV MAE", "Test MAE", "Test RMSE"]
    ]

    st.bar_chart(error_chart)

    st.markdown("---")
    st.markdown("### R² Score Comparison")

    r2_chart = results.set_index("Model")[
        ["CV R²", "Test R²"]
    ]

    st.bar_chart(r2_chart)

    st.caption(
        "R² can be negative on small test sets. A negative score means "
        "the model performed worse than predicting the test-set mean."
    )

    st.markdown("---")
    st.markdown("### Actual vs Predicted Salary")

    selected_model = st.selectbox(
        "Choose a model to inspect",
        options=list(fitted_models.keys()),
        index=list(fitted_models.keys()).index(best_model_name)
    )

    comparison = test_data[selected_model].copy()

    comparison.index = range(1, len(comparison) + 1)
    comparison.index.name = "Test Record"

    st.dataframe(
        comparison.round(2),
        use_container_width=True
    )

    chart_data = comparison.reset_index()

    st.markdown("#### Prediction Details")

    st.bar_chart(
        chart_data.set_index("Test Record")[
            ["Actual Salary", "Predicted Salary"]
        ]
    )

    st.markdown("---")
    st.markdown("### Model Selection Notes")

    st.write(
        f"The model with the lowest cross-validation MAE in this run "
        f"is **{best_model_name}**."
    )

    st.warning(
        "The dataset contains only a small number of records. "
        "A model that performs best in this experiment may not "
        "generalize well to new salary data. Collecting more "
        "representative records is recommended."
    )

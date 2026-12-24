
"""
SalaryIQ - Advanced Prediction History Management.

Stores salary predictions and the professional factors
used to generate them in the current Streamlit session.
"""

from datetime import datetime

import pandas as pd
import streamlit as st


HISTORY_KEY = "salaryiq_prediction_history"


def record_prediction(experience, prediction, input_data=None):
    """
    Save a prediction and its input factors.

    input_data should be a one-row DataFrame containing
    the seven prediction features.
    """

    if HISTORY_KEY not in st.session_state:
        st.session_state[HISTORY_KEY] = []

    record = {
        "Date & Time": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "Years of Experience": float(experience),
        "Estimated Salary (INR)": round(float(prediction), 2),
        "Model": "Random Forest"
    }

    if input_data is not None and not input_data.empty:
        for column in input_data.columns:
            record[column] = input_data.iloc[0][column]

    st.session_state[HISTORY_KEY].append(record)


def render_prediction_history():
    """Display, download, and clear prediction history."""

    st.markdown("---")
    st.markdown("## 📊 Prediction History")

    history = st.session_state.get(HISTORY_KEY, [])

    if not history:
        st.info(
            "No predictions recorded yet. "
            "Make a salary prediction to see it here."
        )
        return

    history_df = pd.DataFrame(history)

    salary_column = "Estimated Salary (INR)"

    total_predictions = len(history_df)
    average_prediction = history_df[salary_column].mean()
    highest_prediction = history_df[salary_column].max()
    lowest_prediction = history_df[salary_column].min()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Predictions",
        total_predictions
    )

    col2.metric(
        "Average Estimate",
        f"₹{average_prediction:,.0f}"
    )

    col3.metric(
        "Highest Estimate",
        f"₹{highest_prediction:,.0f}"
    )

    col4.metric(
        "Lowest Estimate",
        f"₹{lowest_prediction:,.0f}"
    )

    st.markdown("---")
    st.markdown("### Your Previous Predictions")

    display_history = history_df.iloc[::-1].reset_index(drop=True)

    st.dataframe(
        display_history,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")
    st.markdown("### Prediction Trends")

    trend_data = history_df.copy()

    trend_data["Prediction Number"] = range(
        1,
        len(trend_data) + 1
    )

    trend_data = trend_data.set_index("Prediction Number")

    st.line_chart(
        trend_data[[salary_column]],
        use_container_width=True
    )

    st.markdown("---")
    st.markdown("### Export Your History")

    csv_data = history_df.to_csv(
        index=False
    ).encode("utf-8")

    col1, col2 = st.columns(2)

    with col1:
        st.download_button(
            "⬇ Download Prediction History",
            data=csv_data,
            file_name="salaryiq_prediction_history.csv",
            mime="text/csv",
            use_container_width=True
        )

    with col2:
        if st.button(
            "🗑 Clear Prediction History",
            use_container_width=True
        ):
            st.session_state[HISTORY_KEY] = []
            st.rerun()

    st.caption(
        "History is stored in the current Streamlit session. "
        "It may not persist after the session ends."
    )

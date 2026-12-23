
"""SalaryIQ - Prediction History Management."""

from datetime import datetime

import pandas as pd
import streamlit as st


HISTORY_KEY = "salaryiq_prediction_history"


def record_prediction(experience, prediction):
    """Save a prediction in the current user's Streamlit session."""

    if HISTORY_KEY not in st.session_state:
        st.session_state[HISTORY_KEY] = []

    st.session_state[HISTORY_KEY].append({
        "Date & Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Years of Experience": float(experience),
        "Estimated Salary": round(float(prediction), 2),
        "Model": "Linear Regression"
    })


def render_prediction_history():
    """Display, download, and clear the prediction history."""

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

    total_predictions = len(history_df)
    average_prediction = history_df["Estimated Salary"].mean()
    highest_prediction = history_df["Estimated Salary"].max()

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Predictions", total_predictions)
    col2.metric("Average Estimate", f"{average_prediction:,.2f}")
    col3.metric("Highest Estimate", f"{highest_prediction:,.2f}")

    st.markdown("### Your Previous Predictions")

    st.dataframe(
        history_df.iloc[::-1],
        use_container_width=True,
        hide_index=True
    )

    csv_data = history_df.to_csv(index=False).encode("utf-8")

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

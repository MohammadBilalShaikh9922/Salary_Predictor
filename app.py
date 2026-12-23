
import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from datetime import datetime

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import train_test_split

from model_comparison_page import render_model_comparison
from prediction_history import (
    record_prediction,
    render_prediction_history
)


# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.pkl"
DATA_PATH = ROOT / "Salary_Data.csv"

st.set_page_config(
    page_title="SalaryIQ | Salary Intelligence",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# CUSTOM STYLING
# =========================================================

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 10% 0%, #102b35 0%, transparent 35%),
            linear-gradient(135deg, #071016, #0a151d 55%, #08131a);
        color: #edf5f7;
    }

    h1, h2, h3 {
        font-family: 'Space Grotesk', sans-serif !important;
        color: #f1f8fa !important;
    }

    [data-testid="stSidebar"] {
        background: #09141b;
        border-right: 1px solid #203640;
    }

    [data-testid="stSidebar"] * {
        color: #d9e8ed;
    }

    .hero {
        padding: 30px;
        border: 1px solid #28515b;
        border-radius: 20px;
        background: linear-gradient(120deg, #102c35, #10202b 65%, #112b30);
        margin-bottom: 25px;
        box-shadow: 0 15px 45px rgba(0,0,0,0.18);
    }

    .hero-label {
        color: #55dfc0;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 3px;
        text-transform: uppercase;
    }

    .hero h1 {
        font-size: clamp(30px, 5vw, 46px);
        margin: 12px 0 8px;
    }

    .hero p {
        color: #b7cbd2;
        font-size: 15px;
        margin-bottom: 0;
    }

    .section-label {
        color: #55dfc0;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
    }

    div[data-testid="stMetric"] {
        background: #10232d;
        border: 1px solid #25434e;
        padding: 18px;
        border-radius: 15px;
    }

    div[data-testid="stMetricLabel"] {
        color: #a9c1c9;
    }

    div[data-testid="stMetricValue"] {
        color: #55dfc0;
        font-family: 'Space Grotesk', sans-serif;
    }

    .result-card {
        background: linear-gradient(135deg, #103b39, #102b35);
        border: 1px solid #28776a;
        border-radius: 18px;
        padding: 25px;
        margin-top: 18px;
    }

    .result-caption {
        color: #a8d9cf;
        font-size: 13px;
        letter-spacing: 1px;
        text-transform: uppercase;
    }

    .result-value {
        color: #65edc9;
        font-family: 'Space Grotesk', sans-serif;
        font-size: clamp(30px, 5vw, 42px);
        font-weight: 700;
        margin-top: 8px;
    }

    .info-card {
        background: #10212b;
        border: 1px solid #24414c;
        border-radius: 15px;
        padding: 18px;
        min-height: 120px;
    }

    .info-card h4 {
        color: #55dfc0;
        margin-bottom: 8px;
    }

    .info-card p {
        color: #b6c9d0;
        font-size: 13px;
    }

    div.stButton > button {
        background: linear-gradient(100deg, #27b99b, #55dfc0);
        color: #061a1a;
        border: none;
        border-radius: 10px;
        font-weight: 700;
        min-height: 45px;
        transition: 0.2s ease;
    }

    div.stButton > button:hover {
        background: #76f1d7;
        color: #061a1a;
        border: none;
        transform: translateY(-2px);
    }

    .stTextInput input, .stNumberInput input {
        background: #10232d;
        color: white;
        border: 1px solid #31505c;
        border-radius: 9px;
    }

    .footer {
        text-align: center;
        color: #819aa4;
        font-size: 12px;
        padding: 25px 0 10px;
        border-top: 1px solid #203640;
        margin-top: 40px;
    }

    hr {
        border-color: #25414b;
    }
</style>
""", unsafe_allow_html=True)


# =========================================================
# LOAD MODEL AND DATA
# =========================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)


try:
    model = load_model()
    dataset = load_dataset()

    required_columns = {"YearsExperience", "Salary"}

    if not required_columns.issubset(dataset.columns):
        st.error("The dataset does not contain the required columns.")
        st.stop()

    dataset = dataset[["YearsExperience", "Salary"]].copy()
    dataset = dataset.dropna()

    if dataset.empty:
        st.error("The salary dataset is empty.")
        st.stop()

except FileNotFoundError as error:
    st.error(f"Required project file not found: {error}")
    st.stop()

except Exception as error:
    st.error(f"Unable to load the application: {error}")
    st.stop()


# =========================================================
# MODEL EVALUATION
# =========================================================

X = dataset[["YearsExperience"]]
y = dataset["Salary"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=0
)

test_predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, test_predictions)
rmse = np.sqrt(mean_squared_error(y_test, test_predictions))
r2 = r2_score(y_test, test_predictions)


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:
    st.markdown("## 💼 SalaryIQ")
    st.caption("SALARY INTELLIGENCE PLATFORM")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Salary Predictor",
            "Dataset Analytics",
            "Model Insights",
            "Model Comparison",
            "Prediction History",
            "About SalaryIQ"
        ]
    )

    st.divider()

    st.markdown("### Model Information")
    st.caption("Predictor: Linear Regression")
    st.caption("Comparison: 4 ML Algorithms")
    st.caption("Input: Years of Experience")
    st.caption("Output: Estimated Salary")

    st.divider()

    st.caption("Developed by Mohammad Bilal Shaikh")


# =========================================================
# HERO SECTION
# =========================================================

def render_hero(title, subtitle, label):
    st.markdown(f"""
    <div class="hero">
        <div class="hero-label">{label}</div>
        <h1>{title}</h1>
        <p>{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# PAGE 1: SALARY PREDICTOR
# =========================================================

if page == "Salary Predictor":

    render_hero(
        "Know Your Earning Potential.",
        "Estimate salary using machine learning and professional experience.",
        "SALARY PREDICTION WORKSPACE"
    )

    col1, col2 = st.columns([1.15, 0.85], gap="large")

    with col1:
        st.markdown("### Enter Your Experience")

        st.write(
            "Provide your professional experience to generate "
            "an estimated salary."
        )

        max_experience = float(dataset["YearsExperience"].max())

        experience = st.number_input(
            "Years of Experience",
            min_value=0.0,
            max_value=50.0,
            value=2.0,
            step=0.5,
            help="Enter your total professional experience in years."
        )

        st.caption(
            f"Dataset experience range: "
            f"{dataset['YearsExperience'].min():.1f} to "
            f"{max_experience:.1f} years"
        )

        predict_button = st.button(
            "Calculate Estimated Salary  →",
            use_container_width=True
        )

    with col2:
        st.markdown("### How It Works")

        st.markdown("""
        <div class="info-card">
            <h4>01 · Experience Analysis</h4>
            <p>Your experience is provided to the trained prediction model.</p>
        </div>
        <br>
        <div class="info-card">
            <h4>02 · Machine Learning</h4>
            <p>Linear Regression estimates salary based on learned relationships.</p>
        </div>
        <br>
        <div class="info-card">
            <h4>03 · Salary Estimation</h4>
            <p>Your estimated salary is displayed with supporting information.</p>
        </div>
        """, unsafe_allow_html=True)

    if predict_button:

        input_data = pd.DataFrame({
            "YearsExperience": [experience]
        })

        prediction = float(model.predict(input_data)[0])

        record_prediction(experience, prediction)

        st.markdown("---")
        st.markdown("### Your Prediction")

        st.markdown(f"""
        <div class="result-card">
            <div class="result-caption">Estimated Annual Salary</div>
            <div class="result-value">{prediction:,.2f}</div>
            <p style="color:#b7d9d2; margin-bottom:0;">
                Based on {experience:.1f} years of professional experience
            </p>
        </div>
        """, unsafe_allow_html=True)

        if experience > max_experience:
            st.warning(
                "Your experience is above the maximum experience in the "
                "training dataset. This estimate involves extrapolation "
                "and may be less reliable."
            )

        elif experience < float(dataset["YearsExperience"].min()):
            st.warning(
                "Your experience is below the minimum experience in "
                "the training dataset. Treat this estimate cautiously."
            )

        st.markdown("#### Prediction Summary")

        summary_col1, summary_col2 = st.columns(2)

        with summary_col1:
            st.metric("Experience", f"{experience:.1f} years")

        with summary_col2:
            st.metric("Estimated Salary", f"{prediction:,.2f}")

        report = pd.DataFrame({
            "Date": [datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
            "Years of Experience": [experience],
            "Estimated Salary": [round(prediction, 2)],
            "Model": ["Linear Regression"]
        })

        st.download_button(
            "⬇ Download Prediction Report",
            data=report.to_csv(index=False).encode("utf-8"),
            file_name="salary_prediction_report.csv",
            mime="text/csv",
            use_container_width=True
        )

    st.markdown("---")

    st.caption(
        "Salary estimates are model outputs, not guaranteed compensation "
        "or verified market salary offers."
    )


# =========================================================
# PAGE 2: DATASET ANALYTICS
# =========================================================

elif page == "Dataset Analytics":

    render_hero(
        "Explore Salary Data.",
        "Understand the relationship between professional experience and salary.",
        "DATA ANALYTICS"
    )

    total_records = len(dataset)
    average_salary = dataset["Salary"].mean()
    highest_salary = dataset["Salary"].max()
    average_experience = dataset["YearsExperience"].mean()

    metric1, metric2, metric3, metric4 = st.columns(4)

    metric1.metric("Total Records", total_records)
    metric2.metric("Average Salary", f"{average_salary:,.0f}")
    metric3.metric("Highest Salary", f"{highest_salary:,.0f}")
    metric4.metric("Average Experience", f"{average_experience:.1f} yrs")

    st.markdown("---")

    st.markdown("### Experience vs Salary")

    st.scatter_chart(
        dataset,
        x="YearsExperience",
        y="Salary",
        x_label="Years of Experience",
        y_label="Salary",
        use_container_width=True
    )

    st.markdown("### Dataset Overview")

    tab1, tab2 = st.tabs(["Data Preview", "Statistical Summary"])

    with tab1:
        st.dataframe(
            dataset,
            use_container_width=True,
            hide_index=True
        )

    with tab2:
        st.dataframe(
            dataset.describe().round(2),
            use_container_width=True
        )

    st.download_button(
        "⬇ Download Dataset",
        data=dataset.to_csv(index=False).encode("utf-8"),
        file_name="salary_dataset.csv",
        mime="text/csv"
    )


# =========================================================
# PAGE 3: MODEL INSIGHTS
# =========================================================

elif page == "Model Insights":

    render_hero(
        "Understand the Model.",
        "Evaluate the performance of the trained salary prediction model.",
        "MODEL PERFORMANCE"
    )

    st.markdown("### Evaluation Metrics")

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric("Mean Absolute Error", f"{mae:,.2f}")
    metric2.metric("Root Mean Squared Error", f"{rmse:,.2f}")
    metric3.metric("R² Score", f"{r2:.4f}")

    st.caption(
        "Metrics are calculated on a held-out test set using the same "
        "80/20 split configuration as the original training notebook."
    )

    st.markdown("---")

    st.markdown("### Actual vs Predicted Salary")

    comparison = pd.DataFrame({
        "Actual Salary": y_test.to_numpy(),
        "Predicted Salary": test_predictions
    })

    st.dataframe(
        comparison.round(2),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Model Relationship")

    experience_range = np.linspace(
        dataset["YearsExperience"].min(),
        dataset["YearsExperience"].max(),
        100
    )

    prediction_curve = model.predict(
        pd.DataFrame({"YearsExperience": experience_range})
    )

    relationship = pd.DataFrame({
        "Years of Experience": experience_range,
        "Predicted Salary": prediction_curve
    }).set_index("Years of Experience")

    st.line_chart(
        relationship,
        use_container_width=True
    )

    if hasattr(model, "coef_"):

        st.markdown("### Model Coefficients")

        st.metric(
            "Estimated Salary Change per Additional Year",
            f"{float(model.coef_[0]):,.2f}"
        )

        st.caption(
            "This is the fitted linear relationship in the dataset's "
            "salary units. It is not a guaranteed salary increase."
        )


# =========================================================
# PAGE 4: MODEL COMPARISON
# =========================================================

elif page == "Model Comparison":

    render_hero(
        "Compare Machine Learning Models.",
        "Benchmark regression algorithms and inspect their performance.",
        "MODEL COMPARISON LAB"
    )

    render_model_comparison(dataset)


# =========================================================
# PAGE 5: PREDICTION HISTORY
# =========================================================

elif page == "Prediction History":

    render_hero(
        "Your Prediction History.",
        "Review, analyze and download your previous salary predictions.",
        "PREDICTION TRACKER"
    )

    render_prediction_history()


# =========================================================
# PAGE 6: ABOUT SALARYIQ
# =========================================================

elif page == "About SalaryIQ":

    render_hero(
        "About SalaryIQ.",
        "A machine learning project focused on salary estimation and data-driven insights.",
        "PROJECT OVERVIEW"
    )

    st.markdown("### Project Description")

    st.write("""
    SalaryIQ is an interactive salary prediction application that uses
    Linear Regression to estimate salary based on years of professional
    experience.

    It combines a machine learning model with an interactive dashboard
    to demonstrate prediction, data analysis, and model evaluation.
    """)

    st.markdown("### Technology Stack")

    tech1, tech2, tech3, tech4 = st.columns(4)

    tech1.markdown("**Python**")
    tech2.markdown("**Pandas**")
    tech3.markdown("**Scikit-learn**")
    tech4.markdown("**Streamlit**")

    st.markdown("---")

    st.markdown("### Machine Learning Workflow")

    st.markdown("""
    1. Load the salary dataset.
    2. Prepare experience and salary features.
    3. Split the data into training and testing sets.
    4. Train a Linear Regression model.
    5. Evaluate the trained model.
    6. Generate salary estimates from user inputs.
    """)

    st.markdown("### Project Information")

    st.write("**Project:** SalaryIQ – Salary Prediction System")
    st.write("**Prediction Algorithm:** Linear Regression")
    st.write(
        "**Comparison Algorithms:** Linear Regression, Polynomial Regression, "
        "Decision Tree and Random Forest"
    )
    st.write("**Input Feature:** Years of Experience")
    st.write("**Prediction Target:** Salary")
    st.write("**Developer:** Mohammad Bilal Shaikh")

    st.markdown("---")

    st.markdown("### Important Disclaimer")

    st.info(
        "This application is an educational machine learning demonstration. "
        "Predictions are based on a small dataset and should not be treated "
        "as actual salary offers or guaranteed market compensation."
    )


# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div class="footer">
    <strong>SalaryIQ</strong> · Salary Intelligence Platform<br>
    Built with Python, Machine Learning and Streamlit<br>
    © 2026 Mohammad Bilal Shaikh
</div>
""", unsafe_allow_html=True)

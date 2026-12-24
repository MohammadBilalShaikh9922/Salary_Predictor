
"""
SalaryIQ - Salary Intelligence Platform
Multi-feature salary prediction dashboard.
"""

from pathlib import Path
from datetime import datetime

import pandas as pd
import streamlit as st

from model_training import (
    FEATURE_COLUMNS,
    CATEGORICAL_FEATURES,
    load_salary_dataset,
    train_salary_model,
    predict_salary
)

from model_comparison_page import render_model_comparison
from prediction_history import (
    record_prediction,
    render_prediction_history
)


# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parent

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
# LOAD DATA AND TRAIN MODEL
# =========================================================

@st.cache_data
def load_dataset():
    return load_salary_dataset()


@st.cache_resource
def load_trained_model():
    data = load_dataset()
    return train_salary_model(data)


try:
    dataset = load_dataset()
    model, metrics, model_comparison = load_trained_model()

except Exception as error:
    st.error(f"Unable to initialize SalaryIQ: {error}")
    st.info(
        "Check that Salary_Data.csv and model_training.py "
        "are present and committed in your repository."
    )
    st.stop()


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def render_hero(title, subtitle, label):
    st.markdown(f"""
    <div class="hero">
        <div class="hero-label">{label}</div>
        <h1>{title}</h1>
        <p>{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)


def format_salary(value):
    return f"₹{value:,.0f}"


def get_category_options(column):
    values = (
        dataset[column]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )
    return sorted(values)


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
    st.caption("Predictor: Random Forest")
    st.caption("Comparison: 4 ML Algorithms")
    st.caption("Input: 7 Salary Factors")
    st.caption("Currency: Indian Rupees (INR)")

    st.divider()

    st.caption("Developed by Mohammad Bilal Shaikh")


# =========================================================
# PAGE 1: SALARY PREDICTOR
# =========================================================

if page == "Salary Predictor":

    render_hero(
        "Know Your Earning Potential.",
        "Estimate salary using multiple professional and career factors.",
        "SALARY PREDICTION WORKSPACE"
    )

    st.markdown("### Enter Your Professional Details")

    st.write(
        "Complete the fields below to generate a personalized "
        "machine learning salary estimate."
    )

    with st.form("salary_prediction_form"):

        col1, col2 = st.columns(2, gap="large")

        with col1:
            experience = st.number_input(
                "Years of Experience",
                min_value=0.0,
                max_value=50.0,
                value=2.0,
                step=0.5
            )

            education = st.selectbox(
                "Education Level",
                get_category_options("EducationLevel")
            )

            job_role = st.selectbox(
                "Job Role",
                get_category_options("JobRole")
            )

            industry = st.selectbox(
                "Industry",
                get_category_options("Industry")
            )

        with col2:
            location = st.selectbox(
                "Work Location",
                get_category_options("Location")
            )

            company_size = st.selectbox(
                "Company Size",
                get_category_options("CompanySize")
            )

            primary_skill = st.selectbox(
                "Primary Skill",
                get_category_options("PrimarySkill")
            )

            st.markdown("#### Prediction Currency")
            st.info("Indian Rupee (INR) · Annual Salary")

        predict_button = st.form_submit_button(
            "Calculate Estimated Salary  →",
            use_container_width=True
        )

    if predict_button:

        input_data = pd.DataFrame([{
            "YearsExperience": experience,
            "EducationLevel": education,
            "JobRole": job_role,
            "Industry": industry,
            "Location": location,
            "CompanySize": company_size,
            "PrimarySkill": primary_skill
        }])

        try:
            prediction = predict_salary(model, input_data)

            # Save the prediction and all seven input factors.
            record_prediction(
                experience,
                prediction,
                input_data=input_data
            )

            st.markdown("---")
            st.markdown("### Your Prediction")

            st.markdown(f"""
            <div class="result-card">
                <div class="result-caption">
                    Estimated Annual Salary
                </div>
                <div class="result-value">
                    ₹{prediction:,.2f}
                </div>
                <p style="color:#b7d9d2; margin-bottom:0;">
                    Estimated using seven professional and career factors.
                </p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("#### Prediction Summary")

            summary1, summary2, summary3 = st.columns(3)

            summary1.metric(
                "Experience",
                f"{experience:.1f} years"
            )

            summary2.metric(
                "Job Role",
                job_role
            )

            summary3.metric(
                "Estimated Salary",
                format_salary(prediction)
            )

            st.markdown("#### Your Submitted Details")

            st.dataframe(
                input_data,
                use_container_width=True,
                hide_index=True
            )

            report = input_data.copy()
            report["Estimated Annual Salary (INR)"] = round(
                prediction, 2
            )
            report["Prediction Date"] = datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )

            st.download_button(
                "⬇ Download Prediction Report",
                data=report.to_csv(index=False).encode("utf-8"),
                file_name="salaryiq_prediction_report.csv",
                mime="text/csv",
                use_container_width=True
            )

        except Exception as error:
            st.error(f"Prediction failed: {error}")

    st.markdown("---")

    st.markdown("### How SalaryIQ Works")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="info-card">
            <h4>01 · Career Profile</h4>
            <p>Provide experience, education, role and professional details.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <h4>02 · Machine Learning</h4>
            <p>The trained Random Forest model analyzes the supplied factors.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="info-card">
            <h4>03 · Salary Estimation</h4>
            <p>Receive an estimated annual salary in Indian Rupees.</p>
        </div>
        """, unsafe_allow_html=True)


# =========================================================
# PAGE 2: DATASET ANALYTICS
# =========================================================

elif page == "Dataset Analytics":

    render_hero(
        "Explore Salary Data.",
        "Discover patterns across professional roles, industries and locations.",
        "DATA ANALYTICS"
    )

    total_records = len(dataset)
    average_salary = dataset["Salary"].mean()
    highest_salary = dataset["Salary"].max()
    average_experience = dataset["YearsExperience"].mean()

    metric1, metric2, metric3, metric4 = st.columns(4)

    metric1.metric("Total Records", f"{total_records:,}")
    metric2.metric("Average Salary", format_salary(average_salary))
    metric3.metric("Highest Salary", format_salary(highest_salary))
    metric4.metric("Average Experience", f"{average_experience:.1f} yrs")

    st.markdown("---")

    st.markdown("### Experience vs Salary")

    st.scatter_chart(
        dataset,
        x="YearsExperience",
        y="Salary",
        x_label="Years of Experience",
        y_label="Annual Salary (INR)",
        use_container_width=True
    )

    st.markdown("---")
    st.markdown("### Salary Distribution by Category")

    category = st.selectbox(
        "Choose a category",
        [
            "JobRole",
            "EducationLevel",
            "Industry",
            "Location",
            "CompanySize",
            "PrimarySkill"
        ]
    )

    category_summary = (
        dataset.groupby(category)["Salary"]
        .mean()
        .sort_values(ascending=False)
        .reset_index()
    )

    category_summary["Salary"] = category_summary["Salary"].round(0)

    st.bar_chart(
        category_summary.set_index(category),
        y="Salary",
        use_container_width=True
    )

    st.markdown("---")
    st.markdown("### Dataset Overview")

    tab1, tab2, tab3 = st.tabs([
        "Data Preview",
        "Statistical Summary",
        "Dataset Information"
    ])

    with tab1:
        st.dataframe(
            dataset,
            use_container_width=True,
            hide_index=True
        )

    with tab2:
        st.dataframe(
            dataset.describe(include="all").transpose(),
            use_container_width=True
        )

    with tab3:
        information = pd.DataFrame({
            "Column": dataset.columns,
            "Data Type": [
                str(dtype) for dtype in dataset.dtypes
            ],
            "Missing Values": [
                int(dataset[column].isna().sum())
                for column in dataset.columns
            ],
            "Unique Values": [
                int(dataset[column].nunique())
                for column in dataset.columns
            ]
        })

        st.dataframe(
            information,
            use_container_width=True,
            hide_index=True
        )

    st.download_button(
        "⬇ Download Dataset",
        data=dataset.to_csv(index=False).encode("utf-8"),
        file_name="salaryiq_dataset.csv",
        mime="text/csv"
    )

    st.warning(
        "This version uses a synthetic educational dataset. "
        "Its values are simulated and do not represent verified "
        "salary survey results."
    )


# =========================================================
# PAGE 3: MODEL INSIGHTS
# =========================================================

elif page == "Model Insights":

    render_hero(
        "Understand the Model.",
        "Explore how the trained machine learning model performs.",
        "MODEL PERFORMANCE"
    )

    st.markdown("### Evaluation Metrics")

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric(
        "Mean Absolute Error",
        format_salary(metrics["MAE"])
    )

    metric2.metric(
        "Root Mean Squared Error",
        format_salary(metrics["RMSE"])
    )

    metric3.metric(
        "R² Score",
        f"{metrics['R2']:.4f}"
    )

    st.caption(
        "Evaluation uses a held-out test set. Results are specific "
        "to this synthetic dataset and should not be treated as "
        "proof of real-world salary prediction accuracy."
    )

    st.markdown("---")

    st.markdown("### Training Information")

    info1, info2, info3 = st.columns(3)

    info1.metric(
        "Training Records",
        metrics["Training Records"]
    )

    info2.metric(
        "Testing Records",
        metrics["Testing Records"]
    )

    info3.metric(
        "Input Features",
        len(FEATURE_COLUMNS)
    )

    st.markdown("---")

    st.markdown("### Actual vs Predicted Salary")

    st.dataframe(
        model_comparison.round(2),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Actual vs Predicted Visualization")

    chart_data = model_comparison.reset_index(drop=True)
    chart_data.index = range(1, len(chart_data) + 1)
    chart_data.index.name = "Test Record"

    st.line_chart(
        chart_data,
        use_container_width=True
    )

    st.markdown("---")

    st.markdown("### Model Configuration")

    st.write("**Algorithm:** Random Forest Regressor")
    st.write("**Number of Trees:** 300")
    st.write("**Maximum Tree Depth:** 18")
    st.write("**Training/Test Split:** 80% / 20%")
    st.write("**Preprocessing:** Scaling and One-Hot Encoding")

    st.info(
        "Categorical features are converted into numerical "
        "representations through One-Hot Encoding before training."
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

    st.caption(
        "Prediction history is currently stored in the active "
        "Streamlit session. It may not persist between sessions."
    )


# =========================================================
# PAGE 6: ABOUT SALARYIQ
# =========================================================

elif page == "About SalaryIQ":

    render_hero(
        "About SalaryIQ.",
        "A multi-feature machine learning project focused on salary estimation.",
        "PROJECT OVERVIEW"
    )

    st.markdown("### Project Description")

    st.write("""
    SalaryIQ is an interactive salary intelligence platform.

    It uses multiple professional and career-related factors to
    estimate annual salary. The application combines machine learning,
    data analytics, model evaluation and prediction tracking in one
    dashboard.
    """)

    st.markdown("### Prediction Features")

    feature_labels = {
        "YearsExperience": "Years of Experience",
        "EducationLevel": "Education Level",
        "JobRole": "Job Role",
        "Industry": "Industry",
        "Location": "Work Location",
        "CompanySize": "Company Size",
        "PrimarySkill": "Primary Skill"
    }

    for feature in FEATURE_COLUMNS:
        st.markdown(f"- **{feature_labels.get(feature, feature)}**")

    st.markdown("---")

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
    2. Validate and prepare numerical and categorical features.
    3. Preprocess missing values and categorical variables.
    4. Split the dataset into training and testing sets.
    5. Train a Random Forest regression pipeline.
    6. Evaluate model performance.
    7. Generate salary estimates from user inputs.
    8. Compare multiple machine learning algorithms.
    """)

    st.markdown("### Project Information")

    st.write("**Project:** SalaryIQ – Salary Intelligence Platform")
    st.write("**Prediction Algorithm:** Random Forest Regressor")
    st.write(
        "**Comparison Algorithms:** Linear Regression, Decision Tree, "
        "Random Forest and Extra Trees"
    )
    st.write("**Input Features:** 7")
    st.write("**Prediction Target:** Annual Salary")
    st.write("**Currency:** INR")
    st.write("**Developer:** Mohammad Bilal Shaikh")

    st.markdown("---")

    st.markdown("### Important Disclaimer")

    st.info(
        "SalaryIQ is an educational machine learning demonstration. "
        "The current dataset contains synthetic simulated records, "
        "not verified salary survey data. Predictions are estimates "
        "and must not be treated as actual salary offers or guaranteed "
        "market compensation."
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

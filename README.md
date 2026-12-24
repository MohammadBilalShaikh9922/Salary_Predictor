
# 💼 SalaryIQ — Salary Intelligence Platform

<p align="center">
  <strong>A Multi-Feature Machine Learning Salary Prediction Application</strong>
</p>

<p align="center">
  <a href="https://salarypredictor-66bhapp9oprgoyxmmpg4hkn.streamlit.app/">
    🚀 Live Application
  </a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python" />
  <img src="https://img.shields.io/badge/Streamlit-Application-FF4B4B?logo=streamlit" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange?logo=scikitlearn" />
  <img src="https://img.shields.io/badge/Status-Active-success" />
</p>

---

## 🌟 Overview

**SalaryIQ** is an interactive Salary Intelligence Platform built using Python, Streamlit, Pandas and Scikit-learn.

The application uses multiple professional and career-related factors to estimate annual salary. It combines machine learning predictions, dataset analytics, model evaluation, algorithm benchmarking and prediction history in one dashboard.

Instead of relying only on years of experience, SalaryIQ considers seven different input features to generate salary estimates.

**Live Application:**  
https://salarypredictor-66bhapp9oprgoyxmmpg4hkn.streamlit.app/

---

## ✨ Key Features

### 1. 💰 Salary Predictor

Generate estimated annual salary using seven professional factors:

- Years of Experience
- Education Level
- Job Role
- Industry
- Work Location
- Company Size
- Primary Skill

The application processes the submitted details through a trained Random Forest regression pipeline.

### 2. 📊 Dataset Analytics

Explore the salary dataset through:

- Total dataset records
- Average salary
- Highest salary
- Average experience
- Experience vs. salary visualization
- Salary distribution by professional category
- Dataset preview
- Statistical summary
- Missing-value and data-type information
- Dataset CSV download

### 3. 🧠 Model Insights

Understand the performance of the trained prediction model.

Evaluation metrics include:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score
- Training and testing record counts
- Actual vs. predicted salary comparison

### 4. 🤖 Model Comparison

Compare four machine learning regression algorithms:

| Algorithm | Description |
|---|---|
| Linear Regression | Baseline linear regression |
| Decision Tree | Non-linear decision-based learning |
| Random Forest | Ensemble of decision trees |
| Extra Trees | Randomized tree ensemble |

Model evaluation includes:

- 5-fold cross-validation
- Cross-validation MAE
- Cross-validation R²
- Test MAE
- Test RMSE
- Test R²
- Actual vs. predicted salary comparison
- Downloadable comparison report

The comparison dashboard identifies the model with the lowest cross-validation MAE for each benchmark run.

### 5. 📜 Prediction History

Track previously generated predictions.

Features include:

- Prediction date and time
- Experience and estimated salary
- Submitted professional factors
- Total prediction count
- Average estimated salary
- Highest and lowest estimates
- Prediction trend visualization
- CSV export
- Clear history option

**Note:** Prediction history is currently stored in the active Streamlit session. It is not permanent database storage.

### 6. ℹ️ About SalaryIQ

Explore the project overview, technologies, machine learning workflow, prediction features and important disclaimers.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| Pandas | Dataset processing and analysis |
| NumPy | Numerical computation |
| Scikit-learn | Machine learning and model evaluation |
| Joblib | Model serialization support in the project environment |

---

## 🧠 Machine Learning Workflow

SalaryIQ follows a structured machine learning workflow:

1. Load the salary dataset.
2. Validate and clean the dataset.
3. Separate input features and target salary.
4. Handle missing numerical and categorical values.
5. Scale numerical features.
6. Encode categorical features using One-Hot Encoding.
7. Split data into training and testing sets.
8. Train the Random Forest regression pipeline.
9. Evaluate the trained model.
10. Generate salary predictions from user inputs.
11. Benchmark multiple regression algorithms.

### Main Prediction Model

**Algorithm:** Random Forest Regressor

The training pipeline uses:

- 300 decision trees
- Maximum tree depth of 18
- Numerical imputation
- Categorical imputation
- Standard scaling
- One-Hot Encoding

---

## 📁 Project Structure

```text
Salary_Predictor/
│
├── app.py
├── model_training.py
├── model_benchmark.py
├── model_comparison_page.py
├── prediction_history.py
│
├── Salary_Data.csv
├── Salary_predict.ipynb
├── model.pkl
│
├── generate_dataset.py
├── requirements.txt
└── README.md
```

### Important Files

| File | Purpose |
|---|---|
| `app.py` | Main Streamlit application |
| `model_training.py` | Dataset preparation and model training |
| `model_benchmark.py` | Regression algorithm benchmarking |
| `model_comparison_page.py` | Interactive model comparison dashboard |
| `prediction_history.py` | Prediction tracking and history |
| `Salary_Data.csv` | Salary dataset |
| `generate_dataset.py` | Dataset generation utility |
| `requirements.txt` | Python dependencies |
| `Salary_predict.ipynb` | Jupyter Notebook experimentation |
| `model.pkl` | Legacy serialized model artifact |

---

## 📂 Dataset Information

The project uses `Salary_Data.csv`.

The expanded dataset contains 1,500 simulated records and includes the following columns:

| Column | Description |
|---|---|
| YearsExperience | Professional experience |
| EducationLevel | Education qualification |
| JobRole | Professional job role |
| Industry | Employment industry |
| Location | Work location |
| CompanySize | Company size category |
| PrimarySkill | Main professional skill |
| Salary | Annual salary |
| Currency | Salary currency |
| SalaryPeriod | Salary payment period |
| DataType | Dataset record type |

**Currency:** INR  
**Salary Period:** Annual

> ⚠️ Dataset Disclaimer: The current dataset contains synthetic educational data. Its records are simulated and do not represent verified salary surveys or actual market compensation. Model performance should therefore be interpreted as an educational experiment, not proof of real-world prediction accuracy.

---

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/MohammadBilalShaikh9922/Salary_Predictor.git
```

### 2. Navigate to the Project Folder

```bash
cd Salary_Predictor
```

### 3. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate it:

**Windows:**

```bash
venv\Scripts\activate
```

**macOS / Linux:**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser, normally at:

```text
http://localhost:8501
```

---

## 📦 Requirements

The project dependencies are listed in `requirements.txt`.

```text
streamlit
pandas
numpy
scikit-learn
joblib
```

---

## 🚀 Deployment

SalaryIQ is deployed using **Streamlit Community Cloud**.

Live deployment:

https://salarypredictor-66bhapp9oprgoyxmmpg4hkn.streamlit.app/

The application is connected to its GitHub repository, allowing committed application changes to trigger deployment updates.

---

## 🔮 Future Improvements

Potential future enhancements include:

- Permanent prediction history using a database
- User accounts and personalized dashboards
- More advanced regression algorithms
- Feature importance visualization
- Hyperparameter optimization
- Model explainability using SHAP
- Real-world verified salary datasets
- Downloadable professional salary reports
- Expanded model evaluation and monitoring

---

## 👨‍💻 Author

**Mohammad Bilal Shaikh**

B.E. Computer Engineering

Marathwada Mitramandal Institute of Technology, Pune

**GitHub:**  
https://github.com/MohammadBilalShaikh9922

**LinkedIn:**  
https://www.linkedin.com/in/mohammad-bilal-shaikh-2a73b3327/

---

## 📄 License

This project is developed for educational, learning and demonstration purposes.

---

<p align="center">
  <strong>SalaryIQ — Turning Career Data into Salary Insights.</strong>
  <br>
  Built with Python, Machine Learning and Streamlit.
</p>

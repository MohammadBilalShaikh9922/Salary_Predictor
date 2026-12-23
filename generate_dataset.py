
"""
SalaryIQ - India Salary Dataset Generator
Generates 1,500 synthetic salary records.

IMPORTANT:
This is simulated educational data, not real salary survey data.
All salaries are annual INR amounts.
"""

import numpy as np
import pandas as pd
from pathlib import Path


# =========================================================
# CONFIGURATION
# =========================================================

RANDOM_STATE = 42
RECORD_COUNT = 1500

rng = np.random.default_rng(RANDOM_STATE)


# =========================================================
# JOB ROLE INFORMATION
# =========================================================

roles = {
    "Data Analyst": (420000, 65000, "SQL / Python"),
    "Data Scientist": (700000, 105000, "Python / Machine Learning"),
    "Machine Learning Engineer": (850000, 125000, "Python / TensorFlow"),
    "Software Developer": (550000, 85000, "Java / Python"),
    "Frontend Developer": (450000, 65000, "JavaScript / React"),
    "Backend Developer": (600000, 90000, "Python / Java"),
    "Data Engineer": (750000, 110000, "SQL / Spark"),
    "Business Analyst": (450000, 65000, "Excel / Power BI"),
    "Cloud Engineer": (700000, 100000, "AWS / Azure"),
    "Cybersecurity Analyst": (550000, 80000, "Security / Networking"),
    "AI Engineer": (900000, 135000, "Python / Deep Learning"),
    "DevOps Engineer": (650000, 95000, "Docker / Kubernetes")
}


# =========================================================
# CATEGORIES
# =========================================================

industries = [
    "Information Technology",
    "Banking & Finance",
    "Healthcare",
    "E-commerce",
    "Telecommunications",
    "Manufacturing",
    "Education",
    "Consulting"
]

locations = [
    "Pune",
    "Mumbai",
    "Bengaluru",
    "Hyderabad",
    "Chennai",
    "Delhi NCR",
    "Kolkata",
    "Ahmedabad",
    "Jaipur",
    "Kochi"
]

education_levels = [
    "Diploma",
    "Bachelor's",
    "Master's",
    "PhD"
]

company_sizes = [
    "Startup",
    "Small",
    "Medium",
    "Large",
    "Enterprise"
]


# =========================================================
# SALARY ADJUSTMENTS
# =========================================================

education_bonus = {
    "Diploma": -25000,
    "Bachelor's": 0,
    "Master's": 90000,
    "PhD": 180000
}

location_bonus = {
    "Pune": 35000,
    "Mumbai": 85000,
    "Bengaluru": 95000,
    "Hyderabad": 65000,
    "Chennai": 45000,
    "Delhi NCR": 80000,
    "Kolkata": 10000,
    "Ahmedabad": 15000,
    "Jaipur": 5000,
    "Kochi": 12000
}

industry_bonus = {
    "Information Technology": 70000,
    "Banking & Finance": 90000,
    "Healthcare": 30000,
    "E-commerce": 65000,
    "Telecommunications": 40000,
    "Manufacturing": 15000,
    "Education": -20000,
    "Consulting": 60000
}

company_bonus = {
    "Startup": -45000,
    "Small": -15000,
    "Medium": 25000,
    "Large": 65000,
    "Enterprise": 105000
}


# =========================================================
# GENERATE FEATURES
# =========================================================

job_roles = rng.choice(
    list(roles.keys()),
    size=RECORD_COUNT
)

experience = np.round(
    rng.uniform(0.5, 20.0, size=RECORD_COUNT),
    1
)

education = rng.choice(
    education_levels,
    size=RECORD_COUNT,
    p=[0.08, 0.58, 0.29, 0.05]
)

industry = rng.choice(
    industries,
    size=RECORD_COUNT
)

location = rng.choice(
    locations,
    size=RECORD_COUNT
)

company_size = rng.choice(
    company_sizes,
    size=RECORD_COUNT,
    p=[0.12, 0.18, 0.30, 0.25, 0.15]
)


# =========================================================
# GENERATE SALARY
# =========================================================

base_salary = np.array([
    roles[role][0]
    for role in job_roles
], dtype=float)

experience_growth = np.array([
    roles[role][1]
    for role in job_roles
], dtype=float)

noise = rng.normal(
    loc=0,
    scale=85000,
    size=RECORD_COUNT
)

salary = (
    base_salary
    + experience * experience_growth
    + np.array([education_bonus[x] for x in education])
    + np.array([location_bonus[x] for x in location])
    + np.array([industry_bonus[x] for x in industry])
    + np.array([company_bonus[x] for x in company_size])
    + noise
)

salary = np.clip(salary, 240000, None)

salary = np.round(salary / 1000) * 1000


# =========================================================
# CREATE DATAFRAME
# =========================================================

dataset = pd.DataFrame({

    "YearsExperience": experience,

    "EducationLevel": education,

    "JobRole": job_roles,

    "Industry": industry,

    "Location": location,

    "CompanySize": company_size,

    "PrimarySkill": [
        roles[role][2]
        for role in job_roles
    ],

    "Salary": salary.astype(int),

    "Currency": "INR",

    "SalaryPeriod": "Annual",

    "DataType": "Synthetic"

})


# =========================================================
# DATA VALIDATION
# =========================================================

dataset = dataset.drop_duplicates()

dataset = dataset.dropna()

dataset = dataset.reset_index(drop=True)


# =========================================================
# SAVE DATASET
# =========================================================

OUTPUT_PATH = Path(__file__).resolve().parent / "Salary_Data.csv"

dataset.to_csv(
    OUTPUT_PATH,
    index=False
)


# =========================================================
# GENERATION REPORT
# =========================================================

print("\n" + "=" * 55)
print("          SALARYIQ DATASET GENERATION")
print("=" * 55)

print(f"\nTotal Records: {len(dataset):,}")

print(f"Total Columns: {len(dataset.columns)}")

print(
    f"\nMinimum Salary: "
    f"₹{dataset['Salary'].min():,.0f}"
)

print(
    f"Maximum Salary: "
    f"₹{dataset['Salary'].max():,.0f}"
)

print(
    f"Average Salary: "
    f"₹{dataset['Salary'].mean():,.0f}"
)

print("\nAvailable Job Roles:")
print(dataset["JobRole"].value_counts())

print("\nDataset Preview:")
print(dataset.head())

print("\nMissing Values:")
print(dataset.isnull().sum())

print("\nDataset saved successfully!")
print(f"Location: {OUTPUT_PATH}")

print("\nIMPORTANT: This dataset contains synthetic data.")
print("=" * 55)

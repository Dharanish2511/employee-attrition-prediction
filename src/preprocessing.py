"""Leakage-safe data preparation shared by training and evaluation."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Attrition"
TARGET_MAP = {"Current employee": 0, "Voluntary Resignation": 1}
DROP_COLUMNS = [TARGET, "Attrition_binary", "EmployeeNumber", "Application ID", "EmployeeCount", "Over18", "StandardHours", "Employee Source"]
NUMERIC_CANDIDATES = ["Age", "DailyRate", "DistanceFromHome", "Education", "EnvironmentSatisfaction", "HourlyRate", "JobInvolvement", "JobLevel", "JobSatisfaction", "MonthlyIncome", "MonthlyRate", "NumCompaniesWorked", "PercentSalaryHike", "PerformanceRating", "RelationshipSatisfaction", "StockOptionLevel", "TotalWorkingYears", "TrainingTimesLastYear", "WorkLifeBalance", "YearsAtCompany", "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager"]
VALID_CATEGORIES = {
    "BusinessTravel": {"Non-Travel", "Travel_Rarely", "Travel_Frequently"}, "Department": {"Sales", "Research & Development", "Human Resources"},
    "EducationField": {"Life Sciences", "Medical", "Marketing", "Technical Degree", "Human Resources", "Other"}, "Gender": {"Female", "Male"},
    "JobRole": {"Sales Executive", "Research Scientist", "Laboratory Technician", "Manufacturing Director", "Healthcare Representative", "Manager", "Sales Representative", "Research Director", "Human Resources"},
    "MaritalStatus": {"Single", "Married", "Divorced"}, "OverTime": {"Yes", "No"},
}


def load_and_clean(path: Path):
    """Return cleaned modelling data; transformations are fitted only after splitting."""
    data = pd.read_csv(path, low_memory=False)
    data[TARGET] = data[TARGET].astype("string").str.strip()
    data["Attrition_binary"] = data[TARGET].map(TARGET_MAP)
    data = data[data["Attrition_binary"].notna()].copy()
    for column in NUMERIC_CANDIDATES:
        if column in data:
            data[column] = pd.to_numeric(data[column], errors="coerce")
    for column, valid_values in VALID_CATEGORIES.items():
        if column in data:
            values = data[column].astype("string").str.strip().replace({"Y": "Yes"})
            # Use NumPy NaN (rather than pandas.NA) for sklearn's object imputer.
            cleaned = values.where(values.isin(valid_values), pd.NA)
            data[column] = cleaned.to_numpy(dtype=object, na_value=np.nan)
    features = [column for column in data.columns if column not in DROP_COLUMNS]
    # Remove records identical after identifier removal before making a holdout split.
    data = data.drop_duplicates(subset=features + ["Attrition_binary"]).reset_index(drop=True)
    X_data = data[features].copy()
    y_data = data["Attrition_binary"].astype(int)
    numeric_columns = X_data.select_dtypes(include=np.number).columns.tolist()
    categorical_columns = X_data.select_dtypes(exclude=np.number).columns.tolist()
    return data, X_data, y_data, numeric_columns, categorical_columns


def make_preprocessor(numeric_columns, categorical_columns):
    return ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_columns),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical_columns),
    ])

"""
classification_train.py

Train a Credit Score Classification model (Good / Standard / Poor) using:
- robust cleaning for the Kaggle "Credit Score Classification" dataset
- preprocessing (impute + encode + scale)
- SMOTE for class imbalance
- RandomForest model
- saves a single trained pipeline + label encoder

Run:
  python src/classification_train.py --train_csv data/raw/Creditscore_train.csv --out_dir artifacts
"""

import os
import re
import argparse
import warnings
from typing import Optional, Dict

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

from sklearn.ensemble import RandomForestClassifier

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

import joblib

warnings.filterwarnings("ignore")


# -----------------------------
# Cleaning helpers
# -----------------------------
MONTH_MAP: Dict[str, int] = {
    "January": 1, "February": 2, "March": 3, "April": 4,
    "May": 5, "June": 6, "July": 7, "August": 8,
    "September": 9, "October": 10, "November": 11, "December": 12
}


def credit_history_to_months(val: Optional[str]) -> float:
    """
    Convert "22 Years and 3 Months" -> 267
    If missing or unparsable -> NaN
    """
    if pd.isna(val):
        return np.nan
    s = str(val)

    # expected: "<Y> Years and <M> Months"
    # handle small variations safely
    m = re.match(r"^\s*(\d+)\s+Years?\s+and\s+(\d+)\s+Months?\s*$", s)
    if not m:
        return np.nan
    years = int(m.group(1))
    months = int(m.group(2))
    return float(years * 12 + months)


def strip_underscores_and_to_numeric(series: pd.Series) -> pd.Series:
    """
    Many columns look numeric but are stored as strings with '_' or garbage.
    This function:
    - turns series to string
    - removes '_' characters
    - coerces to numeric (invalid -> NaN)
    """
    s = series.astype(str)
    s = s.replace({"nan": np.nan, "None": np.nan, "": np.nan})
    s = s.str.replace("_", "", regex=False)
    return pd.to_numeric(s, errors="coerce")


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Minimal, production-style cleaning to ensure:
    - correct dtypes
    - garbage placeholders -> NaN
    - key features converted to numeric
    """
    df = df.copy()

    # 1) Month name -> month number
    if "Month" in df.columns:
        df["Month"] = df["Month"].map(MONTH_MAP)

    # 2) Known "garbage" placeholders in categorical columns
    # (we'll impute them later with most_frequent)
    garbage_map = {
        "Occupation": "_______",
        "Credit_Mix": "_",
        "Payment_Behaviour": "!@9#%8",
        "SSN": "#F%$D@*&8",
        "Changed_Credit_Limit": "_",
        "Monthly_Balance": "__-333333333333333333333333333__",
    }
    for col, bad in garbage_map.items():
        if col in df.columns:
            df[col] = df[col].replace(bad, np.nan)

    # 3) Type_of_Loan nulls -> "Not Specified" (matches your notebook)
    if "Type_of_Loan" in df.columns:
        df["Type_of_Loan"] = df["Type_of_Loan"].fillna("Not Specified")

    # 4) Credit_History_Age -> months numeric
    if "Credit_History_Age" in df.columns:
        df["Credit_History_Age"] = df["Credit_History_Age"].apply(credit_history_to_months)

    # 5) Columns that are numeric-but-stored-as-object in the Kaggle CSV
    numeric_like_cols = [
        "Age",
        "Annual_Income",
        "Num_of_Loan",
        "Num_of_Delayed_Payment",
        "Changed_Credit_Limit",
        "Outstanding_Debt",
        "Amount_invested_monthly",
        "Monthly_Balance",
    ]
    for col in numeric_like_cols:
        if col in df.columns:
            df[col] = strip_underscores_and_to_numeric(df[col])

    # 6) Ensure true numeric cols are numeric (if any weirdness exists)
    force_numeric = [
        "Monthly_Inhand_Salary",
        "Num_Credit_Inquiries",
        "Total_EMI_per_month",
        "Credit_Utilization_Ratio",
        "Delay_from_due_date",
        "Interest_Rate",
        "Num_Bank_Accounts",
        "Num_Credit_Card",
        "CASH_ADVANCE_TRX",  # not in this dataset; harmless if missing
        "PURCHASES_TRX",     # not in this dataset; harmless if missing
    ]
    for col in force_numeric:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


# -----------------------------
# Train script
# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", type=str, required=True, help="Path to train.csv")
    parser.add_argument("--out_dir", type=str, default="artifacts", help="Directory to save artifacts")
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Read CSV with low_memory=False to reduce dtype issues
    df = pd.read_csv(args.train_csv, low_memory=False)

    # Basic sanity check
    if "Credit_Score" not in df.columns:
        raise ValueError("Target column 'Credit_Score' not found in the CSV.")

    # Clean
    df = clean_dataframe(df)

    # Drop columns we do NOT want for modeling (same as your notebook)
    drop_cols = [c for c in ["ID", "Customer_ID", "Name", "SSN"] if c in df.columns]
    df = df.drop(columns=drop_cols)

    # Split X/y
    y_raw = df["Credit_Score"].astype(str)
    X_df = df.drop(columns=["Credit_Score"])

    # Target encode (Good/Standard/Poor -> 0/1/2)
    y_encoder = LabelEncoder()
    y = y_encoder.fit_transform(y_raw)

    # Identify categorical vs numeric
    categorical_cols = [c for c in X_df.columns if X_df[c].dtype == "object"]
    numeric_cols = [c for c in X_df.columns if c not in categorical_cols]

    # Preprocessing:
    # - numeric: median impute + minmax scale
    # - categorical: most_frequent impute + ordinal encode (compact, avoids huge one-hot)
    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", MinMaxScaler()),
    ])

    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1
        )),
    ])

    preprocess = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ],
        remainder="drop"
    )

    # Model
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=args.random_state,
        n_jobs=-1
    )

    # Full pipeline with SMOTE (SMOTE must come AFTER preprocessing)
    pipe = ImbPipeline(steps=[
        ("preprocess", preprocess),
        ("smote", SMOTE(random_state=args.random_state)),
        ("model", model)
    ])

    # Train/test split (stratify to keep same class distribution)
    X_train, X_test, y_train, y_test = train_test_split(
        X_df, y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y
    )

    # Fit
    pipe.fit(X_train, y_train)

    # Evaluate
    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print("\n==================== RESULTS ====================")
    print(f"Accuracy: {acc:.4f}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=y_encoder.classes_))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Save artifacts
    model_path = os.path.join(args.out_dir, "credit_score_model_pipeline.joblib")
    encoder_path = os.path.join(args.out_dir, "credit_score_label_encoder.joblib")

    joblib.dump(pipe, model_path)
    joblib.dump(y_encoder, encoder_path)

    print("\nSaved:")
    print(f"- Model pipeline: {model_path}")
    print(f"- Label encoder: {encoder_path}")
    print("=================================================\n")


if __name__ == "__main__":
    main()

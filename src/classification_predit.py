import argparse
import re
import numpy as np
import pandas as pd
import joblib

# -----------------------------
# SAME cleaning logic as train.py
# -----------------------------
MONTH_MAP = {
    "January": 1, "February": 2, "March": 3, "April": 4,
    "May": 5, "June": 6, "July": 7, "August": 8,
    "September": 9, "October": 10, "November": 11, "December": 12
}

def credit_history_to_months(val):
    if pd.isna(val):
        return np.nan
    s = str(val)
    m = re.match(r"^\s*(\d+)\s+Years?\s+and\s+(\d+)\s+Months?\s*$", s)
    if not m:
        return np.nan
    years = int(m.group(1))
    months = int(m.group(2))
    return float(years * 12 + months)

def strip_underscores_and_to_numeric(series: pd.Series) -> pd.Series:
    s = series.astype(str)
    s = s.replace({"nan": np.nan, "None": np.nan, "": np.nan})
    s = s.str.replace("_", "", regex=False)
    return pd.to_numeric(s, errors="coerce")

def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Month
    if "Month" in df.columns:
        df["Month"] = df["Month"].map(MONTH_MAP)

    # garbage placeholders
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

    # Type_of_Loan
    if "Type_of_Loan" in df.columns:
        df["Type_of_Loan"] = df["Type_of_Loan"].fillna("Not Specified")

    # Credit_History_Age
    if "Credit_History_Age" in df.columns:
        df["Credit_History_Age"] = df["Credit_History_Age"].apply(credit_history_to_months)

    # numeric-looking object columns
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

    # force numeric for some known columns
    force_numeric = [
        "Monthly_Inhand_Salary",
        "Num_Credit_Inquiries",
        "Total_EMI_per_month",
        "Credit_Utilization_Ratio",
        "Delay_from_due_date",
        "Interest_Rate",
        "Num_Bank_Accounts",
        "Num_Credit_Card",
    ]
    for col in force_numeric:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


# -----------------------------
# Prediction script
# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="artifacts/credit_score_model_pipeline.joblib")
    parser.add_argument("--encoder", default="artifacts/credit_score_label_encoder.joblib")
    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--out_csv", default="outputs/predictions.csv")
    args = parser.parse_args()

    pipe = joblib.load(args.model)
    y_encoder = joblib.load(args.encoder)

    X = pd.read_csv(args.input_csv, low_memory=False)

    # ✅ Apply SAME cleaning as training
    X = clean_dataframe(X)

    # ✅ Drop the same columns as training (if present)
    drop_cols = [c for c in ["ID", "Customer_ID", "Name", "SSN", "Credit_Score"] if c in X.columns]
    X = X.drop(columns=drop_cols)

    preds = pipe.predict(X)
    labels = y_encoder.inverse_transform(preds)

    out = X.copy()
    out["Predicted_Credit_Score"] = labels

    # make sure outputs folder exists
    import os
    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)

    out.to_csv(args.out_csv, index=False)
    print(f"Saved predictions -> {args.out_csv}")

if __name__ == "__main__":
    main()

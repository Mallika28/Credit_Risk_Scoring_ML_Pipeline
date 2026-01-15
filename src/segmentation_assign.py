import os
import json
import joblib
import numpy as np
import pandas as pd


RAW_PATH = "data/raw/CC_GENERAL.csv"
ARTIFACT_DIR = "artifacts"
OUTPUT_DIR = "outputs"


def load_artifacts():
    imputer = joblib.load(os.path.join(ARTIFACT_DIR, "cc_imputer.joblib"))
    scaler = joblib.load(os.path.join(ARTIFACT_DIR, "cc_scaler.joblib"))
    pca = joblib.load(os.path.join(ARTIFACT_DIR, "cc_pca.joblib"))
    kmeans = joblib.load(os.path.join(ARTIFACT_DIR, "cc_kmeans.joblib"))

    with open(os.path.join(ARTIFACT_DIR, "cc_feature_list.json"), "r") as f:
        feature_cols = json.load(f)

    return imputer, scaler, pca, kmeans, feature_cols


def log_transform_skewed(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    positively_skewed_cols = [
        "BALANCE",
        "ONEOFF_PURCHASES",
        "INSTALLMENTS_PURCHASES",
        "CASH_ADVANCE",
        "ONEOFF_PURCHASES_FREQUENCY",
        "PURCHASES_INSTALLMENTS_FREQUENCY",
        "CASH_ADVANCE_TRX",
        "PURCHASES_TRX",
        "CREDIT_LIMIT",
        "PAYMENTS",
        "MINIMUM_PAYMENTS",
        "PRC_FULL_PAYMENT",
    ]
    for col in positively_skewed_cols:
        if col in X.columns:
            X[col] = np.log1p(X[col])
    return X


def main():
    if not os.path.exists(RAW_PATH):
        raise FileNotFoundError(f"Dataset not found: {RAW_PATH}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = pd.read_csv(RAW_PATH)

    # Keep ID
    cust_id = df["CUST_ID"] if "CUST_ID" in df.columns else None

    imputer, scaler, pca, kmeans, feature_cols = load_artifacts()

    X = df[feature_cols].copy()
    for c in feature_cols:
        X[c] = pd.to_numeric(X[c], errors="coerce")

    X_imputed = pd.DataFrame(imputer.transform(X), columns=feature_cols)
    X_log = log_transform_skewed(X_imputed)
    X_scaled = scaler.transform(X_log)
    X_pca = pca.transform(X_scaled)

    clusters = kmeans.predict(X_pca)

    out = df.copy()
    out["Segment"] = clusters

    # Optional: friendly names for segments (you can rename later from notebook)
    # out["Segment_Name"] = out["Segment"].map({0: "Segment 0", 1: "Segment 1", 2: "Segment 2", 3: "Segment 3"})

    out_path = os.path.join(OUTPUT_DIR, "customer_segments.csv")
    out.to_csv(out_path, index=False)

    print("\n==================== SEGMENTATION DONE ====================")
    print(f"Saved: {out_path}")
    if cust_id is not None:
        print("Includes CUST_ID + Segment column.")
    print("===========================================================")


if __name__ == "__main__":
    main()

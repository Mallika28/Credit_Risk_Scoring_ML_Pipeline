import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans


RAW_PATH = "data/raw/CC_GENERAL.csv"
ARTIFACT_DIR = "artifacts"
RANDOM_STATE = 42


def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at: {path}\n"
            f"Put CC_GENERAL.csv inside data/raw/ and name it exactly CC_GENERAL.csv"
        )
    return pd.read_csv(path)


def preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    # Keep original CUST_ID separately (useful for outputs)
    if "CUST_ID" in df.columns:
        df = df.copy()

    # All features except ID
    feature_cols = [c for c in df.columns if c != "CUST_ID"]

    X = df[feature_cols].copy()

    # Ensure numeric (dataset should already be numeric, but this is safety)
    for c in feature_cols:
        X[c] = pd.to_numeric(X[c], errors="coerce")

    return X, feature_cols


def log_transform_skewed(X: pd.DataFrame) -> pd.DataFrame:
    """
    Optional: apply log(1+x) to skewed positive-ish columns
    This matches your Kaggle approach and often helps KMeans.
    """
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
            # log1p handles 0 safely
            X[col] = np.log1p(X[col])

    return X


def choose_k_elbow(X_pca: np.ndarray, k_min: int = 2, k_max: int = 10) -> dict:
    """
    Compute inertia for elbow plot.
    We'll still default to k=4 (as in Kaggle),
    but save these values so you can show them in notebooks.
    """
    results = {}
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        km.fit(X_pca)
        results[k] = float(km.inertia_)
    return results


def main():
    os.makedirs(ARTIFACT_DIR, exist_ok=True)

    print("Loading data...")
    df = load_data(RAW_PATH)

    print("Preprocessing...")
    X, feature_cols = preprocess(df)

    # Impute missing values (median is safe for numeric)
    imputer = SimpleImputer(strategy="median")
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=feature_cols)

    # Log transform skewed columns (optional but recommended)
    X_log = log_transform_skewed(X_imputed)

    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_log)

    # PCA (keep 95% variance, matches your notebook)
    pca = PCA(n_components=0.95, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)

    # Elbow metrics (save for notebook/README)
    elbow = choose_k_elbow(X_pca, k_min=2, k_max=10)
    with open(os.path.join(ARTIFACT_DIR, "cc_elbow_inertia.json"), "w") as f:
        json.dump(elbow, f, indent=2)

    # Train KMeans (K=4 matches your Kaggle conclusion)
    k = 4
    kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    kmeans.fit(X_pca)

    # Save artifacts
    joblib.dump(imputer, os.path.join(ARTIFACT_DIR, "cc_imputer.joblib"))
    joblib.dump(scaler, os.path.join(ARTIFACT_DIR, "cc_scaler.joblib"))
    joblib.dump(pca, os.path.join(ARTIFACT_DIR, "cc_pca.joblib"))
    joblib.dump(kmeans, os.path.join(ARTIFACT_DIR, "cc_kmeans.joblib"))

    with open(os.path.join(ARTIFACT_DIR, "cc_feature_list.json"), "w") as f:
        json.dump(feature_cols, f, indent=2)

    print("\n==================== TRAINING DONE ====================")
    print(f"Rows: {df.shape[0]}, Features: {len(feature_cols)}")
    print(f"PCA components kept: {pca.n_components_}")
    print(f"Trained KMeans clusters: {k}")
    print("Saved artifacts:")
    print("- artifacts/cc_imputer.joblib")
    print("- artifacts/cc_scaler.joblib")
    print("- artifacts/cc_pca.joblib")
    print("- artifacts/cc_kmeans.joblib")
    print("- artifacts/cc_feature_list.json")
    print("- artifacts/cc_elbow_inertia.json")
    print("=======================================================")


if __name__ == "__main__":
    main()

"""
Customer Churn Prediction
-------------------------
Generates a realistic synthetic telecom churn dataset and compares two
classification models (Logistic Regression vs Random Forest) to predict
which customers are likely to churn.

Fully offline: the dataset is generated locally with NumPy (fixed seed).
Outputs:
    - results/metrics.json   (accuracy + ROC-AUC for both models)
    - results/roc_curve.png  (ROC curves for both models)

Run:
    python train.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
RESULTS_DIR = Path(__file__).resolve().parent / "results"


# ---------------------------------------------------------------------------
# 1. Synthetic dataset
# ---------------------------------------------------------------------------
def generate_dataset(n_samples: int = 2000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Create a realistic synthetic telecom customer dataset."""
    rng = np.random.default_rng(seed)

    tenure = rng.integers(0, 73, size=n_samples)  # months with the company
    monthly_charges = np.round(rng.normal(65, 30, size=n_samples).clip(18, 120), 2)
    contract_type = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_samples,
        p=[0.55, 0.25, 0.20],
    )
    internet_service = rng.choice(
        ["Fiber optic", "DSL", "No"], size=n_samples, p=[0.45, 0.35, 0.20]
    )
    support_calls = rng.poisson(1.2, size=n_samples).clip(0, 9)
    payment_method = rng.choice(
        ["Electronic check", "Credit card", "Bank transfer", "Mailed check"],
        size=n_samples,
        p=[0.35, 0.30, 0.22, 0.13],
    )
    senior_citizen = rng.integers(0, 2, size=n_samples)
    paperless_billing = rng.integers(0, 2, size=n_samples)
    total_charges = np.round(monthly_charges * np.maximum(tenure, 1) * rng.normal(1, 0.05, n_samples), 2)

    df = pd.DataFrame(
        {
            "tenure": tenure,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "contract_type": contract_type,
            "internet_service": internet_service,
            "support_calls": support_calls,
            "payment_method": payment_method,
            "senior_citizen": senior_citizen,
            "paperless_billing": paperless_billing,
        }
    )

    # Ground-truth churn probability: short tenure, month-to-month contracts,
    # high charges, fiber service and many support calls all raise churn risk.
    logit = (
        -1.4
        - 0.045 * df["tenure"]
        + 0.012 * df["monthly_charges"]
        + 0.45 * df["support_calls"]
        + np.where(df["contract_type"] == "Month-to-month", 1.15, 0.0)
        + np.where(df["contract_type"] == "One year", -0.35, 0.0)
        + np.where(df["contract_type"] == "Two year", -0.95, 0.0)
        + np.where(df["internet_service"] == "Fiber optic", 0.45, 0.0)
        + np.where(df["payment_method"] == "Electronic check", 0.35, 0.0)
        + 0.25 * df["senior_citizen"]
    )
    churn_prob = 1 / (1 + np.exp(-logit))
    df["churn"] = (rng.random(n_samples) < churn_prob).astype(int)
    return df


# ---------------------------------------------------------------------------
# 2. Model pipelines
# ---------------------------------------------------------------------------
def build_preprocessor(df: pd.DataFrame) -> ColumnTransformer:
    numeric_features = [
        "tenure",
        "monthly_charges",
        "total_charges",
        "support_calls",
        "senior_citizen",
        "paperless_billing",
    ]
    categorical_features = ["contract_type", "internet_service", "payment_method"]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = generate_dataset()
    print(f"Dataset: {df.shape[0]} rows | churn rate: {df['churn'].mean():.1%}")

    X = df.drop(columns=["churn"])
    y = df["churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    preprocessor = build_preprocessor(df)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }

    metrics = {}
    plt.figure(figsize=(7, 6))

    for name, model in models.items():
        pipeline = Pipeline(
            steps=[("preprocessor", preprocessor), ("model", model)]
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)
        metrics[name] = {"accuracy": round(float(acc), 4), "roc_auc": round(float(auc), 4)}

        print(f"\n=== {name} ===")
        print(f"Accuracy : {acc:.4f}")
        print(f"ROC-AUC  : {auc:.4f}")
        print(classification_report(y_test, y_pred, target_names=["Stayed", "Churned"]))

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")

    # Save ROC plot
    plt.plot([0, 1], [0, 1], "k--", label="Random (AUC = 0.500)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Customer Churn Prediction — ROC Curves")
    plt.legend(loc="lower right")
    plt.tight_layout()
    roc_path = RESULTS_DIR / "roc_curve.png"
    plt.savefig(roc_path, dpi=120)
    plt.close()

    # Save metrics
    metrics_path = RESULTS_DIR / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved metrics -> {metrics_path}")
    print(f"Saved ROC plot -> {roc_path}")


if __name__ == "__main__":
    main()

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ---------------------------------------------------------
# 1. Generate Realistic Raw Customer Churn Dataset
# ---------------------------------------------------------
def generate_customer_churn_data(n_samples: int = 600, seed: int = 42) -> pd.DataFrame:
    """
    Simulates raw customer transactional, support interaction, and demographic data.
    """
    rng = np.random.default_rng(seed)

    tenure_months = rng.integers(1, 60, size=n_samples)
    total_transactions = np.maximum(1, (tenure_months * rng.uniform(0.5, 4.0, size=n_samples)).astype(int))
    avg_order_base = rng.normal(65.0, 22.0, size=n_samples).clip(12.0, 200.0)
    total_spend = total_transactions * avg_order_base

    support_tickets = rng.poisson(lam=1.8, size=n_samples)
    days_since_last_interaction = rng.integers(1, 180, size=n_samples)
    age = rng.integers(21, 70, size=n_samples)
    contract_type = rng.choice(["Month-to-Month", "One-Year", "Two-Year"], size=n_samples, p=[0.55, 0.25, 0.20])
    region = rng.choice(["North", "South", "East", "West"], size=n_samples)

    # Inject realistic missing values to test pipeline imputation
    total_spend_with_na = total_spend.astype(float)
    na_idx = rng.choice(n_samples, size=20, replace=False)
    total_spend_with_na[na_idx] = np.nan

    # Churn probability driven by inactivity, high support friction, low spend, & month-to-month contract
    logit = (
        0.025 * (days_since_last_interaction - 60)
        + 0.45 * (support_tickets - 2)
        - 0.03 * tenure_months
        - 0.015 * avg_order_base
        + np.where(contract_type == "Month-to-Month", 0.9, -0.6)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    churn = (rng.uniform(0, 1, size=n_samples) < prob).astype(int)

    return pd.DataFrame({
        "age": age,
        "tenure_months": tenure_months,
        "total_transactions": total_transactions,
        "total_spend": total_spend_with_na,
        "support_tickets": support_tickets,
        "days_since_last_interaction": days_since_last_interaction,
        "contract_type": contract_type,
        "region": region,
        "churn": churn,
    })


# ---------------------------------------------------------
# 2. Custom Scikit-Learn Feature Engineering Transformer
# ---------------------------------------------------------
class CustomerFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Creates domain-specific behavioral features inside the scikit-learn Pipeline
    so transformations remain identical across CV folds and production inference:
      1. avg_transaction_value: total_spend / total_transactions
      2. interaction_frequency: total_transactions / tenure_months
      3. support_ticket_rate: support_tickets / tenure_months
      4. recency_to_tenure_ratio: days_since_last_interaction / (tenure_months * 30)
    """

    def fit(self, X: pd.DataFrame, y=None):
        self.median_spend_ = X["total_spend"].median()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        spend_filled = df["total_spend"].fillna(self.median_spend_)
        safe_tenure = np.maximum(df["tenure_months"], 1)
        safe_txns = np.maximum(df["total_transactions"], 1)

        df["avg_transaction_value"] = spend_filled / safe_txns
        df["interaction_frequency"] = df["total_transactions"] / safe_tenure
        df["support_ticket_rate"] = df["support_tickets"] / safe_tenure
        df["recency_to_tenure_ratio"] = df["days_since_last_interaction"] / (safe_tenure * 30.0)
        return df


# ---------------------------------------------------------
# 3. Build End-to-End Scikit-Learn Pipeline
# ---------------------------------------------------------
def build_churn_pipeline() -> Pipeline:
    numeric_features = [
        "age",
        "tenure_months",
        "total_transactions",
        "total_spend",
        "support_tickets",
        "days_since_last_interaction",
        "avg_transaction_value",
        "interaction_frequency",
        "support_ticket_rate",
        "recency_to_tenure_ratio",
    ]
    categorical_features = ["contract_type", "region"]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ])

    pipeline = Pipeline(steps=[
        ("feature_engineering", CustomerFeatureEngineer()),
        ("preprocessing", preprocessor),
        ("feature_selection", SelectFromModel(GradientBoostingClassifier(random_state=42), threshold="0.5*mean")),
        ("classifier", GradientBoostingClassifier(n_estimators=120, learning_rate=0.08, max_depth=3, random_state=42)),
    ])

    return pipeline


# ---------------------------------------------------------
# 4. Cross-Validation, Persistence & Production Inference
# ---------------------------------------------------------
if __name__ == "__main__":
    df = generate_customer_churn_data(n_samples=600, seed=42)
    X = df.drop(columns=["churn"])
    y = df["churn"]

    print("=== DATASET OVERVIEW ===")
    print(f"Total Customer Records: {len(df)} | Churn Rate: {y.mean():.1%}\n")

    churn_pipeline = build_churn_pipeline()

    # 5-Fold Stratified Cross-Validation (prevents any data leakage)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {"roc_auc": "roc_auc", "f1": "f1", "accuracy": "accuracy"}
    cv_results = cross_validate(churn_pipeline, X, y, cv=cv, scoring=scoring, n_jobs=-1)

    print("=== 5-FOLD STRATIFIED CROSS-VALIDATION RESULTS ===")
    print(f"ROC AUC  : {cv_results['test_roc_auc'].mean():.4f} (+/- {cv_results['test_roc_auc'].std():.4f})")
    print(f"F1 Score : {cv_results['test_f1'].mean():.4f} (+/- {cv_results['test_f1'].std():.4f})")
    print(f"Accuracy : {cv_results['test_accuracy'].mean():.4f} (+/- {cv_results['test_accuracy'].std():.4f})\n")

    # Fit on full dataset and save pipeline artifact via joblib
    churn_pipeline.fit(X, y)
    model_path = "churn_prediction_pipeline.joblib"
    joblib.dump(churn_pipeline, model_path)
    print(f"[PERSISTENCE] Saved complete pipeline artifact to '{model_path}'.\n")

    # Reload pipeline and demonstrate inference on unseen customer records
    loaded_pipeline = joblib.load(model_path)
    new_customers = pd.DataFrame([
        {
            "age": 29,
            "tenure_months": 3,
            "total_transactions": 2,
            "total_spend": 70.0,
            "support_tickets": 5,
            "days_since_last_interaction": 135,
            "contract_type": "Month-to-Month",
            "region": "North",
        },
        {
            "age": 46,
            "tenure_months": 42,
            "total_transactions": 95,
            "total_spend": 7800.0,
            "support_tickets": 0,
            "days_since_last_interaction": 6,
            "contract_type": "Two-Year",
            "region": "West",
        },
    ])

    preds = loaded_pipeline.predict(new_customers)
    probs = loaded_pipeline.predict_proba(new_customers)[:, 1]

    print("=== PRODUCTION INFERENCE ON NEW CUSTOMERS ===")
    for i, (pred, prob) in enumerate(zip(preds, probs), start=1):
        label = "HIGH CHURN RISK" if pred == 1 else "RETAINED"
        print(f"Customer #{i} -> Prediction: {label:<16} | Churn Probability: {prob:.2%}")

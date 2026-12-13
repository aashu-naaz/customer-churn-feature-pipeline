# customer-churn-feature-pipeline
End-to-end scikit-learn feature engineering, selection, and gradient boosting pipeline for customer churn prediction with cross-validation and joblib persistence.
# Custom Feature Engineering Pipeline for Customer Churn Prediction

A modular, leak-free `scikit-learn` feature engineering and classification pipeline for predicting customer churn from transactional, support, and demographic data, built for **Machine Learning (M.Sc CS I)**.

---

## Pipeline Architecture

1. **Custom Domain Feature Engineering (`CustomerFeatureEngineer`):**
   - `avg_transaction_value`: Average monetary value per customer transaction (`total_spend / total_transactions`).
   - `interaction_frequency`: Monthly transaction rate (`total_transactions / tenure_months`).
   - `support_ticket_rate`: Customer friction metric (`support_tickets / tenure_months`).
   - `recency_to_tenure_ratio`: Inactivity relative to account age (`days_since_last_interaction / (tenure_months * 30)`).

2. **Unified `ColumnTransformer` Preprocessing:**
   - Numerical features: Median imputation (`SimpleImputer`) + zero-mean unit-variance scaling (`StandardScaler`).
   - Categorical features: Most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")`.

3. **Automated Feature Selection & Classification:**
   - Selects high-importance features via `SelectFromModel` and trains a `GradientBoostingClassifier`.

4. **Leak-Free Cross-Validation & `joblib` Persistence:**
   - Evaluates mean and standard deviation for **ROC AUC**, **F1 Score**, and **Accuracy** using 5-fold `StratifiedKFold`.
   - Exports the complete fitted pipeline to `churn_prediction_pipeline.joblib` and demonstrates reloading for inference on unseen customer records.

---

## How to Run

```bash
pip install -r requirements.txt
python churn_pipeline.py

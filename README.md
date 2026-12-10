# Customer Churn Prediction 📉

A machine learning classification project that predicts which telecom customers are likely to **churn** (cancel their subscription), so a business can target retention efforts at the customers who need them most.

## Problem

Customer churn is expensive — acquiring a new customer costs far more than keeping an existing one. This project builds and compares two classifiers that estimate the probability a customer will churn based on their tenure, charges, contract type, and support history.

## Approach

1. **Data generation** — a realistic synthetic telecom dataset is generated locally with NumPy (fixed seed, fully reproducible, no downloads).
2. **Preprocessing** — a scikit-learn `ColumnTransformer` handles the feature types:
   - Numeric features: median imputation + standard scaling
   - Categorical features: most-frequent imputation + one-hot encoding
3. **Modeling** — two models are trained inside identical pipelines:
   - Logistic Regression
   - Random Forest (300 trees)
4. **Evaluation** — stratified 80/20 train/test split; accuracy, ROC-AUC, and a full classification report are printed, and ROC curves are plotted.

## Dataset

Synthetic dataset of **2,000 customers** (churn rate ≈ 34.7%) with features:

| Feature | Description |
|---|---|
| `tenure` | Months the customer has been with the company |
| `monthly_charges` / `total_charges` | Billing amounts |
| `contract_type` | Month-to-month, One year, or Two year |
| `internet_service` | Fiber optic, DSL, or None |
| `support_calls` | Number of support calls made |
| `payment_method`, `senior_citizen`, `paperless_billing` | Account attributes |

Churn risk in the data rises with month-to-month contracts, short tenure, high monthly charges, fiber service, and frequent support calls — mirroring patterns seen in real telecom data.

## Results

Results from running `train.py` (saved to `results/metrics.json`):

| Model | Accuracy | ROC-AUC |
|---|---|---|
| **Logistic Regression** | **0.7500** | **0.8249** |
| Random Forest | 0.7325 | 0.7860 |

Logistic Regression performed best on this dataset. An ROC-AUC of **0.82** shows the model ranks a random churning customer above a random staying customer about 82% of the time — useful for prioritizing retention offers.

![ROC Curves](results/roc_curve.png)

## How to Run

```bash
# 1. (Optional) create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train and evaluate
python train.py
```

Outputs are written to `results/metrics.json` and `results/roc_curve.png`.

## Project Structure

```
customer-churn-prediction/
├── train.py              # Dataset generation, training, evaluation
├── requirements.txt
├── results/
│   ├── metrics.json      # Accuracy & ROC-AUC for both models
│   └── roc_curve.png     # ROC curves
├── LICENSE
└── README.md
```

## Future Improvements

- Handle class imbalance with class weights or SMOTE and compare recall on churners
- Hyperparameter tuning with cross-validation / GridSearchCV
- Add SHAP-based feature importance explanations
- Try gradient boosting (e.g., XGBoost / HistGradientBoosting)
- Deploy the trained model behind a small FastAPI/Streamlit app

## License

MIT — see [LICENSE](LICENSE).

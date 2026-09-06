# Credit Risk Scoring: Predicting Loan Default

A machine learning project that predicts borrower creditworthiness using the [German Credit Data](https://www.openml.org/d/31) dataset, with a focus on identifying high-risk applicants (potential defaults) to support lending decisions.

## Problem

Given financial and demographic information about a loan applicant, predict whether they are a **good** (low-risk) or **bad** (high-risk) credit risk. This mirrors real-world credit scoring and counterparty risk assessment tasks used in banking and financial risk management.

## Dataset

- **Source:** [German Credit Data](https://www.openml.org/d/31) (OpenML, `credit-g`)
- **Size:** 1,000 records, 20 features (financial, employment, and demographic attributes)
- **Target:** binary classification — `good` / `bad` credit risk
- **Class balance:** ~70% good / ~30% bad (imbalanced)

## Approach

1. **Exploratory Data Analysis** — data structure, missing values, target distribution
2. **Preprocessing** — categorical encoding, stratified train/test split (80/20)
3. **Modeling** — three models compared:
   - Logistic Regression (baseline, then with class balancing)
   - Random Forest (hyperparameters tuned via `GridSearchCV`, 5-fold CV)
   - Gradient Boosting (baseline, then with sample weighting for class imbalance)
4. **Evaluation** — ROC-AUC, precision/recall (with emphasis on recall for the high-risk class, since missing a defaulter is costlier than a false alarm)
5. **Interpretation** — feature importance analysis

## Results

| Model | ROC-AUC | Recall (bad) | Precision (bad) |
|---|---|---|---|
| Logistic Regression (balanced) | 0.729 | 0.72 | 0.48 |
| Random Forest (default) | 0.780 | 0.58 | 0.55 |
| **Random Forest (tuned)** | **0.775** | **0.70** | 0.49 |
| Gradient Boosting (unbalanced) | 0.763 | 0.45 | 0.64 |
| Gradient Boosting (balanced) | 0.755 | 0.70 | 0.48 |

**Best model:** Tuned Random Forest (`max_depth=8`, `n_estimators=200`) — the strongest overall trade-off between ranking quality (ROC-AUC) and correctly identifying high-risk applicants (recall).

**Key finding:** Accuracy alone is misleading on imbalanced data — a naive "always predict good" model would score 70% accuracy while catching zero actual defaults. Explicit class balancing (`class_weight` / `sample_weight`) was essential to make the models useful for the actual business problem.

## Key Risk Drivers

Feature importance analysis identified the most influential factors:
1. Checking account status (liquidity)
2. Credit amount
3. Loan duration
4. Age
5. Loan purpose

These align closely with classical creditworthiness indicators used in financial risk assessment — liquidity, debt exposure, and payment history.

## Tech Stack

Python · pandas · scikit-learn · matplotlib

## Project Structure

```
├── credit_scoring.ipynb   # Main analysis notebook
├── requirements.txt       # Dependencies
└── README.md
```

## Next Steps

- SHAP-based model interpretability
- Testing on a larger dataset (e.g. Home Credit Default Risk)
- Threshold tuning for business-specific cost trade-offs (cost of false positive vs. false negative)

---

🇷🇺 [Русская версия](README.ru.md)

# Customer Churn Prediction — End-to-End Data Analysis

A complete data analysis and machine learning project identifying drivers of customer churn and predicting at-risk subscribers using the IBM Telco dataset.

## Overview

Customer churn costs businesses 5–7× more per lost customer than acquisition. This project answers three questions:
1. **Who** is churning and what do they look like?
2. **Why** are they churning — which service or pricing factors drive it?
3. **Who** is most likely to churn next — so retention teams can act early?

## Key Findings

- Month-to-month customers churn at **42%+** vs. 3% on two-year contracts
- Churn is highest in the **first 6 months** — the critical onboarding window
- Customers without OnlineSecurity or TechSupport churn at **2× the rate**
- Random Forest model achieves **~0.84 ROC-AUC** on held-out test data
- **Top retention lever:** converting month-to-month customers to annual plans

## Project Structure

```
├── Customer_Churn_Analysis.ipynb   # Main analysis notebook
├── requirements.txt                # Python dependencies
└── README.md
```

## What's Inside the Notebook

| Section | Content |
|---|---|
| Data Quality Audit | Null detection, type coercion, blank value handling |
| EDA (7 visualizations) | Churn by contract, tenure, services, demographics, charges |
| Revenue Impact | Annualized revenue at risk by customer segment |
| Feature Engineering | 4 domain-informed features derived from raw data |
| Model Comparison | Logistic Regression vs. Random Forest with ROC & PR curves |
| SHAP Explainability | Feature impact direction for business stakeholders |
| Risk Segmentation | 4-tier priority queue for retention team outreach |
| Recommendations | 6 business actions with estimated retention impact |

## Setup

```bash
pip install -r requirements.txt
jupyter notebook Customer_Churn_Analysis.ipynb
```

The notebook auto-downloads the IBM Telco dataset on first run. If offline, it generates equivalent synthetic data automatically.

## Tools & Libraries

Python · pandas · scikit-learn · SHAP · matplotlib · seaborn · plotly

## Dataset

[IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) — 7,043 customers, 21 features

# Credit Card Fraud Detection

An end-to-end machine learning capstone project that detects fraudulent credit card transactions on highly imbalanced, anonymized transaction data using Python, scikit-learn, and XGBoost.

## Problem Statement

Financial institutions prioritize retaining high-value customers, but credit card fraud causes direct financial losses, chargebacks, manual review overhead, and false declines of legitimate transactions. This project builds a scalable fraud-detection workflow capable of identifying rare fraudulent activity while balancing precision, recall, and operational explainability.

## Dataset Overview

* **Source context:** European cardholder transactions from September 2013 (two-day window; Worldline and Machine Learning Group partnership)


* **Volume:** 284,807 transactions across 30 input features + target `Class` (`1` = fraud, `0` = legitimate)


* **Class imbalance:** 492 fraudulent transactions (~0.17%–0.2% of total records; 99.8%+ legitimate)


* **Features:** Anonymized PCA components (`V1`–`V28`), elapsed `Time` (seconds from first transaction), and `Amount` (no missing values)



## Exploratory Data Analysis & Preprocessing

* **Data quality:** Verified zero null values and inspected summary statistics, skewness, and class ratios.


* **Feature behavior:** Analyzed time-density distributions, correlation heatmaps, VIF multicollinearity checks (noting `Amount` skewness and higher VIF relative to PCA components), and `Class` separation across features such as `V4`, `V11`, `V14`, and `V17`.


* **Imbalance & scaling:** Addressed extreme class skew using oversampling/SMOTE strategies alongside `StandardScaler` scaling, outlier inspection/handling on `Amount`, time-binning concepts, and feature selection (such as RFE / tree-based importance).



## Models & Validation

Evaluated classification approaches suited to tabular and imbalanced data:

* Logistic Regression (baseline / linear comparison)


* K-Nearest Neighbors (KNN) and Decision Trees


* Random Forest and AdaBoost


* XGBoost (selected for final reporting and deployment framing)



Validation and diagnostics emphasized threshold-aware metrics over raw accuracy—Precision, Recall, F1-score, ROC-AUC, confusion matrices, cross-validation, hyperparameter search (`RandomizedSearchCV` / `GridSearchCV`), and feature importance plots.

### Reported XGBoost Highlights (from presentation)

* **Precision (Fraud):** 0.94


* **Recall (Fraud):** 0.91


* **F1-Score (Fraud):** 0.92


* **ROC-AUC:** 0.99



## Repository Contents

* `Final_Project.ipynb` — Exploratory analysis, preprocessing, modeling, and evaluation notebook


* `capstone1.pptx` — Capstone presentation deck


* `CreditCard_Fraud_Final_Presentation.pptx` — Interim/final presentation deck






## Setup & Usage

1. Create and activate a Python environment, then install dependencies (`numpy`, `pandas`, `scikit-learn`, `xgboost`, `imbalanced-learn`, `matplotlib`, `seaborn`, `plotly`, `statsmodels`).


2. Place `creditcard.csv` in the expected working directory (or update the path in `Final_Project.ipynb`).


3. Run `Final_Project.ipynb` to reproduce EDA and model evaluations.



## Future Work & Production Roadmap

* Package the serialized XGBoost model and preprocessing pipeline behind a FastAPI/Flask inference service with input validation.


* Add drift monitoring, alerting, periodic retraining, and explainability tooling (e.g., SHAP) for regulatory review.


* Explore unsupervised anomaly detection, customer segmentation, or cross-border fraud extensions.

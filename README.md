# Loan Approval Prediction Using Machine Learning

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Random%20Forest-F7931E?logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green.svg)

A two-stage Machine Learning project that first predicts whether a loan application will be **Approved** or **Rejected** (Classification) and, **only if approved**, estimates the **approved loan amount** (Regression).

---

## Table of Contents

- [Project Overview](#project-overview)
- [Workflow Architecture](#workflow-architecture)
- [Key Highlights](#key-highlights)
- [Dataset Overview](#dataset-overview)
- [Model Architecture & Results](#model-architecture--results)
- [Sample Prediction](#sample-prediction)
- [Repository Structure](#repository-structure)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
- [Limitations & Future Improvements](#limitations--future-improvements)
- [License](#license)

---

## Project Overview

Real-world lending decisions require answering two sequential questions:

1. **Part A — Classification (`Loan_Status`):** Will the applicant's loan be `Approved` or `Rejected`?
2. **Part B — Regression (`Approved_Loan_Amount`):** Given that the loan is approved, how much will be sanctioned?

> **Important Design Rule:** Rejected applications have a blank (`NaN`) `Approved_Loan_Amount` in the dataset. Those missing values are **intentionally not filled with `0`** — the regression model is trained exclusively on approved loans (1,500 records), and the prediction pipeline never outputs a loan amount for a rejected application.

---

## Workflow Architecture

```mermaid
flowchart LR
    A["Applicant Details<br/>(12 Input Features)"] --> B["One-Hot Encoding &<br/>Column Alignment"]
    B --> C["Random Forest Classifier<br/>(n_estimators=100)"]
    C --> D{"Predicted Status"}
    D -- "Rejected (0)" --> E["Display: Rejected<br/>(No Amount Shown)"]
    D -- "Approved (1)" --> F["Random Forest Regressor<br/>(Trained on Approved Only)"]
    F --> G["Display: Approved +<br/>Estimated Amount (₹)"]
```

---

## Key Highlights

- **Two-stage ML pipeline** combining `RandomForestClassifier` and `RandomForestRegressor`.
- **Leakage-free conditional regression:** drops `Applicant_ID`, `Loan_Status`, and `Approved_Loan_Amount` from model inputs and fits the regressor solely on approved applications.
- **Stratified train/test split** for classification to preserve the 75% / 25% class ratio.
- **Consistent categorical encoding:** applies `pd.get_dummies(..., drop_first=True)` and aligns test/inference columns using `.reindex(columns=..., fill_value=0)`.
- **Interactive CLI prediction:** accepts new applicant profiles directly in the notebook and outputs both the approval decision and (when applicable) the predicted sanctioned amount in ₹.

---

## Dataset Overview

The dataset ([`Loan_Approval_Dataset.xlsx`](./Loan_Approval_Dataset.xlsx)) contains **2,000 loan applications** across **15 columns** (`LN00001` – `LN02000`):

- **Approved:** `1,500` (75.0%)
- **Rejected:** `500` (25.0%)
- **Missing Values:** `0` across all input features; `500` in `Approved_Loan_Amount` (corresponding strictly to the 500 rejected applications)

### Feature Dictionary

| Column | Type | Role | Description / Observed Values |
| :--- | :--- | :--- | :--- |
| `Applicant_ID` | String | Dropped | Unique application ID (`LN00001` – `LN02000`) |
| `Age` | Numeric | Feature | Applicant age in years (`21` – `60`, avg `40.5`) |
| `Marital_Status` | Categorical | Feature | `Married` (1,320), `Single` (680) |
| `Dependents` | Numeric | Feature | Number of dependents (`0` – `3`, avg `1.0`) |
| `Education` | Categorical | Feature | `Graduate` (1,073), `High School` (514), `Post Graduate` (413) |
| `Employment_Type` | Categorical | Feature | `Salaried` (1,256), `Self-Employed` (435), `Business Owner` (309) |
| `Work_Experience_Years` | Numeric | Feature | Years of work experience (`0` – `39`, avg `10.0`) |
| `Annual_Income` | Numeric | Feature | Annual income in ₹ (`₹180,000` – `₹3,833,000`, avg `₹790,590`) |
| `Existing_Monthly_EMI` | Numeric | Feature | Current monthly EMI obligations (`₹0` – `₹135,700`, avg `₹10,459`) |
| `Credit_Score` | Numeric | Feature | Applicant credit score (`404` – `900`, avg `699.6`) |
| `Loan_Purpose` | Categorical | Feature | `Personal` (522), `Home` (487), `Vehicle` (396), `Business` (315), `Education` (280) |
| `Loan_Amount_Requested` | Numeric | Feature | Requested loan amount (`₹90,000` – `₹14,420,000`, avg `₹1,392,925`) |
| `Loan_Term_Months` | Numeric | Feature | Repayment tenure in months (`12` – `240`, avg `88.3`) |
| `Loan_Status` | Categorical | Target (Part A) | `Approved` (1,500) / `Rejected` (500), mapped to `1` / `0` |
| `Approved_Loan_Amount` | Numeric | Target (Part B) | Sanctioned amount (`₹66,000` – `₹12,434,000`, avg `₹1,000,178`; blank if rejected) |

---

## Model Architecture & Results

### Part A: Loan Approval Classification

- **Model:** `RandomForestClassifier(n_estimators=100, random_state=42)`
- **Split:** 80% train (`1,600`) / 20% test (`400`), stratified on `Loan_Status`
- **Test Accuracy:** **87.75%**

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Rejected (0)** | 0.81 | 0.67 | 0.73 | 100 |
| **Approved (1)** | 0.90 | 0.95 | 0.92 | 300 |
| **Macro Avg** | 0.85 | 0.81 | 0.83 | 400 |
| **Weighted Avg** | 0.87 | 0.88 | 0.87 | 400 |

### Part B: Approved Loan Amount Regression

- **Model:** `RandomForestRegressor(n_estimators=100, random_state=42)`
- **Training Scope:** Approved applications only (`1,500` records)
- **Split:** 80% train (`1,200`) / 20% test (`300`)

| Metric | Score |
| :--- | :---: |
| **Mean Absolute Error (MAE)** | **₹96,994.27** |
| **R² Score** | **0.951** |

---

## Sample Prediction

Example interactive run captured from [`Loan_Approval_Prediction.ipynb`](./Loan_Approval_Prediction.ipynb):

| Input Feature | Value |
| :--- | :--- |
| Age | `32` |
| Marital Status | `Single` |
| Dependents | `2` |
| Education | `Graduate` |
| Employment Type | `Salaried` |
| Work Experience (Years) | `12` |
| Annual Income | `₹1,200,000` |
| Existing Monthly EMI | `₹20,000` |
| Credit Score | `750` |
| Loan Purpose | `Home` |
| Loan Amount Requested | `₹1,000,000` |
| Loan Term (Months) | `15` |

**Model Output:**

```text
Predicted Loan Status: Approved
Predicted Approved Loan Amount: ₹ 840780.0
```

> When `status_prediction == 0`, the system outputs:
> `Approved Loan Amount: Not applicable. No amount is shown for a rejected loan.`

---

## Repository Structure

```text
Loan-Approval-Prediction-Using-Machine-Learning/
├── Loan_Approval_Prediction.ipynb  # Main Jupyter Notebook (EDA, training, evaluation, prediction)
├── Loan_Approval_Dataset.xlsx   # Dataset (2,000 applications, 15 columns)
├── README.md                    # Project documentation
└── LICENSE                      # MIT License
```

---

## Tech Stack

- **Language:** Python 3
- **Data Manipulation:** Pandas, NumPy
- **Machine Learning:** Scikit-learn (`RandomForestClassifier`, `RandomForestRegressor`)
- **Excel Support:** OpenPyXL (required by `pandas.read_excel`)
- **Environment:** Jupyter Notebook

---

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/tirthch25/Loan-Approval-Prediction-Using-Machine-Learning.git
cd Loan-Approval-Prediction-Using-Machine-Learning
```

### 2. Install Dependencies

```bash
pip install pandas numpy scikit-learn openpyxl jupyter
```

### 3. Run the Notebook

```bash
jupyter notebook Loan_Approval_Prediction.ipynb
```

Execute the cells sequentially from top to bottom. In **Part C**, enter a new applicant's details when prompted to generate a live approval decision and (if approved) an estimated loan amount.

---

## Limitations & Future Improvements

- **Class Imbalance:** The dataset has a 3:1 Approved-to-Rejected ratio, which lowers recall on the `Rejected` class (`0.67`). Testing `class_weight="balanced"`, threshold tuning, or SMOTE could improve rejection detection.
- **Model Comparison & Tuning:** Benchmark Random Forest against Gradient Boosting, XGBoost, and Logistic/Ridge baselines using cross-validation and hyperparameter tuning.
- **Explainability & EDA:** Add visualizations (distributions, correlation heatmaps, confusion matrix, residual plots, and feature importance charts) to better interpret model decisions.
- **Deployment & Persistence:** Wrap preprocessing and models in `sklearn.pipeline.Pipeline`, save artifacts with `joblib`, and serve predictions via a Streamlit or FastAPI app.

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](./LICENSE) file for details.

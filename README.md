<<<<<<< HEAD
# LoanPrediction AI — Automated Loan Approval Prediction System

A premium dark-themed **Streamlit** application for automated loan approval prediction powered by a pre-trained **Optimized XGBoost** classifier and fitted **Scikit-learn** preprocessing pipeline.

> **Disclaimer:** The saved model was trained on 1,000,000 synthetic Indian-context loan application records. All predictions shown by this application are experimental statistical estimates for academic demonstration and **not** official bank or lending decisions.

---

## Project Structure

```text
title/
├── app.py                        # Main Streamlit multi-page application
├── model_loader.py               # Read-only model loader, validator & inference engine
├── ui_components.py              # Financial dashboard CSS, cards & Plotly charts
├── constants.py                  # Verified metrics, feature schema & INR formatter
├── loan_approval_model (3).pkl   # Existing pre-trained model (unmodified)
├── requirements.txt              # Python dependencies
├── README.md                     # Project documentation
├── .streamlit/
│   └── config.toml               # Streamlit light fintech theme configuration
└── assets/
    └── logo.png                  # Application emblem
```

> **Note:** `model_loader.py` automatically detects `loan_approval_model.pkl` first, and falls back to `loan_approval_model (3).pkl` (or any `loan_approval_model*.pkl` in the project directory) **without modifying, retraining, or replacing the saved file**.

---

## Model Summary (Verified Test Results)

Trained on **1,000,000** synthetic Indian-context loan records (800,000 train / 200,000 test):

| Metric | Score |
| :--- | :---: |
| Accuracy | **89.29%** |
| Precision | **84.08%** |
| Recall | **79.29%** |
| F1-score | **81.62%** |
| ROC-AUC | **95.72%** |
| Balanced Accuracy | **86.43%** |

Confusion Matrix (`n = 200,000`):

```text
[[130995,   9005],   # Actual Rejected: TN=130,995 | FP=9,005
 [ 12425,  47575]]   # Actual Approved: FN=12,425  | TP=47,575
```

---

## Installation

1. Open a terminal in the project folder:
   ```powershell
   cd "C:\Users\keerthana\Desktop\title"
   ```
2. Install the required packages:
   ```powershell
   pip install -r requirements.txt
   ```

---

## Run the Application

```powershell
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

---

## Application Pages

1. **Home Dashboard** — Project overview, KPI summary cards, 4-step automated prediction workflow, and live connected-model snapshot.
2. **Loan Prediction** — Validated 16-feature applicant form grouped into Financial, Personal, Employment, and Loan sections with Indian Rupee (`₹`) inputs, neutral labels for Income and Loan Term, optional demo presets, exact probability gauge, and clear approval/rejection result banner.
3. **Model Performance** — Verified test metrics, interactive Confusion Matrix heatmap, metric comparison bar chart, confusion matrix breakdown, saved hyperparameters, and live **XGBoost Gain** feature importances extracted directly from the trained model.
4. **About Project** — Problem statement, objectives, dataset description, algorithms compared, XGBoost selection rationale, limitations, and runtime compatibility notes.

---

## Compatibility Notes

The saved artifact was originally serialized in Google Colab with **scikit-learn 1.6.1** and **XGBoost 3.4.1** (Linux). When run on newer scikit-learn versions (e.g., 1.9.x) or Windows XGBoost 3.4.1, `model_loader.py` applies lightweight, strictly **in-memory** compatibility shims:

- Registers `sklearn.compose._column_transformer._RemainderColsList` if absent.
- Maps `SimpleImputer._fit_dtype` → `_fill_dtype` if absent.
- Extracts and loads the embedded UBJSON `Model{...}` object via `Booster.load_model()` if `XGBoosterUnserializeFromBuffer` rejects the cross-OS buffer header.

The `.pkl` file itself is never modified.
=======
# Loan_approval_prediction
>>>>>>> da4272b8aa77b9fcf3109ef60f382aa18ff88d8c

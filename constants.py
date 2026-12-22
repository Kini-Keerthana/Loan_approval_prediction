"""Central constants, verified evaluation metrics, and formatting helpers."""

from __future__ import annotations

PROJECT_TITLE = (
    "An Optimized Machine Learning Framework for "
    "Automated Loan Approval Prediction"
)
PROJECT_SHORT_TITLE = "LoanPrediction AI"
PROJECT_SUBTITLE = (
    "Get an instant loan approval prediction using machine learning."
)

# Exact reported evaluation results on the 200,000-record held-out test set
# (80/20 split of 1,000,000 synthetic Indian-context loan records).
DATASET_TOTAL_RECORDS = 1_000_000
TEST_SET_RECORDS = 200_000
TRAIN_SET_RECORDS = 800_000

SELECTED_ALGORITHM = "Optimized XGBoost"

EVALUATION_METRICS = {
    "Accuracy": 89.29,
    "Precision": 84.08,
    "Recall": 79.29,
    "F1-score": 81.62,
    "ROC-AUC": 95.72,
    "Balanced Accuracy": 86.43,
}

# Actual confusion matrix: rows = Actual [Rejected, Approved], cols = Predicted [Rejected, Approved]
CONFUSION_MATRIX = [
    [130995, 9005],
    [12425, 47575],
]

TN = CONFUSION_MATRIX[0][0]
FP = CONFUSION_MATRIX[0][1]
FN = CONFUSION_MATRIX[1][0]
TP = CONFUSION_MATRIX[1][1]

# Exact categorical options verified from the fitted OneHotEncoder in the saved model
CATEGORICAL_OPTIONS = {
    "Employment_Status": ["Salaried", "Self-employed", "Contract", "Unemployed"],
    "Marital_Status": ["Married", "Single"],
    "Education_Level": ["Graduate", "Not Graduate"],
    "Loan_Purpose": ["Business", "Car", "Education", "Home", "Personal"],
    "Property_Area": ["Urban", "Semiurban", "Rural"],
}

# Exact 16 feature names in training order (verified at runtime against artifact['features'])
EXPECTED_FEATURES = [
    "Applicant_Income",
    "Coapplicant_Income",
    "Employment_Status",
    "Age",
    "Marital_Status",
    "Dependents",
    "Credit_Score",
    "Existing_Loans",
    "DTI_Ratio",
    "Savings",
    "Collateral_Value",
    "Loan_Amount",
    "Loan_Term",
    "Loan_Purpose",
    "Property_Area",
    "Education_Level",
]

# Neutral defaults matching the approximate dataset medians observed in the fitted imputer
DEFAULT_APPLICANT = {
    "Applicant_Income": 50900.0,
    "Coapplicant_Income": 16500.0,
    "Employment_Status": "Salaried",
    "Age": 38,
    "Marital_Status": "Married",
    "Dependents": 1,
    "Credit_Score": 645,
    "Existing_Loans": 2,
    "DTI_Ratio": 0.33,
    "Savings": 52000.0,
    "Collateral_Value": 1181000.0,
    "Loan_Amount": 1209000.0,
    "Loan_Term": 60,
    "Loan_Purpose": "Business",
    "Property_Area": "Urban",
    "Education_Level": "Graduate",
}

# Optional quick-fill sample profiles purely for convenient UI demonstration
SAMPLE_PROFILES = {
    "Strong Profile": {
        "Applicant_Income": 120000.0,
        "Coapplicant_Income": 40000.0,
        "Employment_Status": "Salaried",
        "Age": 35,
        "Marital_Status": "Married",
        "Dependents": 1,
        "Credit_Score": 780,
        "Existing_Loans": 0,
        "DTI_Ratio": 0.18,
        "Savings": 500000.0,
        "Collateral_Value": 2500000.0,
        "Loan_Amount": 1000000.0,
        "Loan_Term": 60,
        "Loan_Purpose": "Home",
        "Property_Area": "Urban",
        "Education_Level": "Graduate",
    },
    "Lower-Score Profile": {
        "Applicant_Income": 18000.0,
        "Coapplicant_Income": 0.0,
        "Employment_Status": "Unemployed",
        "Age": 23,
        "Marital_Status": "Single",
        "Dependents": 3,
        "Credit_Score": 480,
        "Existing_Loans": 5,
        "DTI_Ratio": 0.72,
        "Savings": 5000.0,
        "Collateral_Value": 0.0,
        "Loan_Amount": 1500000.0,
        "Loan_Term": 24,
        "Loan_Purpose": "Personal",
        "Property_Area": "Rural",
        "Education_Level": "Not Graduate",
    },
}

# Readable names for preprocessor output features (used in real Feature Importance chart)
FEATURE_DISPLAY_NAMES = {
    "num__Applicant_Income": "Applicant Income",
    "num__Coapplicant_Income": "Coapplicant Income",
    "num__Age": "Age",
    "num__Dependents": "Dependents",
    "num__Credit_Score": "Credit Score",
    "num__Existing_Loans": "Existing Loans",
    "num__DTI_Ratio": "DTI Ratio",
    "num__Savings": "Savings",
    "num__Collateral_Value": "Collateral Value",
    "num__Loan_Amount": "Loan Amount",
    "num__Loan_Term": "Loan Term",
    "cat__Employment_Status_Contract": "Employment: Contract",
    "cat__Employment_Status_Salaried": "Employment: Salaried",
    "cat__Employment_Status_Self-employed": "Employment: Self-employed",
    "cat__Employment_Status_Unemployed": "Employment: Unemployed",
    "cat__Marital_Status_Married": "Marital: Married",
    "cat__Marital_Status_Single": "Marital: Single",
    "cat__Loan_Purpose_Business": "Purpose: Business",
    "cat__Loan_Purpose_Car": "Purpose: Car",
    "cat__Loan_Purpose_Education": "Purpose: Education",
    "cat__Loan_Purpose_Home": "Purpose: Home",
    "cat__Loan_Purpose_Personal": "Purpose: Personal",
    "cat__Property_Area_Rural": "Area: Rural",
    "cat__Property_Area_Semiurban": "Area: Semiurban",
    "cat__Property_Area_Urban": "Area: Urban",
    "cat__Education_Level_Graduate": "Education: Graduate",
    "cat__Education_Level_Not Graduate": "Education: Not Graduate",
}

NUMERIC_FEATURES = [
    "Applicant_Income",
    "Coapplicant_Income",
    "Age",
    "Dependents",
    "Credit_Score",
    "Existing_Loans",
    "DTI_Ratio",
    "Savings",
    "Collateral_Value",
    "Loan_Amount",
    "Loan_Term",
]

CATEGORICAL_FEATURES = [
    "Employment_Status",
    "Marital_Status",
    "Loan_Purpose",
    "Property_Area",
    "Education_Level",
]


def format_inr(value: float | int) -> str:
    """Format a number in Indian Rupee notation (e.g., ₹12,00,000)."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "₹0"

    sign = "-" if num < 0 else ""
    num = abs(num)
    whole = int(round(num))
    s = str(whole)

    if len(s) <= 3:
        return f"{sign}₹{s}"

    last_three = s[-3:]
    rest = s[:-3]
    groups = []
    while len(rest) > 2:
        groups.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        groups.append(rest)
    groups.reverse()
    return f"{sign}₹{','.join(groups)},{last_three}"

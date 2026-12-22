"""LoanPrediction AI — Automated Loan Approval Prediction System.

Project: An Optimized Machine Learning Framework for Automated Loan Approval Prediction
Uses the existing pre-trained XGBoost model and fitted preprocessor without modification.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from constants import (
    CATEGORICAL_OPTIONS,
    DATASET_TOTAL_RECORDS,
    DEFAULT_APPLICANT,
    EVALUATION_METRICS,
    FN,
    FP,
    PROJECT_SHORT_TITLE,
    PROJECT_SUBTITLE,
    PROJECT_TITLE,
    SAMPLE_PROFILES,
    SELECTED_ALGORITHM,
    TEST_SET_RECORDS,
    TN,
    TP,
    format_inr,
)
from model_loader import (
    ModelBundle,
    ModelLoadError,
    PredictionError,
    get_model_metadata,
    load_model_bundle,
    predict_loan,
)
from ui_components import (
    ICONS,
    build_confusion_matrix_chart,
    build_feature_importance_chart,
    build_metrics_bar_chart,
    build_probability_ring,
    inject_css,
    render_field_hint,
    render_form_section_header,
    render_home_metric_card,
    render_kpi_card,
    render_page_header,
    render_topbar,
)

BASE_DIR = Path(__file__).resolve().parent
LOGO_PATH = BASE_DIR / "assets" / "logo.png"
HERO_ART_PATH = BASE_DIR / "assets" / "hero_illustration.svg"

NAV_PAGES = [
    "Home",
    "Loan Prediction",
    "Model Performance",
    "About Project",
]


st.set_page_config(
    page_title=f"{PROJECT_SHORT_TITLE} | Loan Approval Prediction System",
    page_icon=str(LOGO_PATH) if LOGO_PATH.is_file() else ":material/monitoring:",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()


@st.cache_resource(show_spinner="Loading trained LoanPrediction AI model...")
def get_cached_model_bundle() -> ModelBundle:
    """Load the saved model artifact once per server process (read-only)."""
    return load_model_bundle()


@st.cache_data(show_spinner=False)
def _load_hero_art_data_uri() -> str:
    """Read the bespoke SVG illustration as a crisp base64 data URI."""
    if not HERO_ART_PATH.is_file():
        return ""
    encoded = base64.b64encode(HERO_ART_PATH.read_bytes()).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def _init_state() -> None:
    """Initialize navigation and form input defaults in session state."""
    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = "Home"
    for key, value in DEFAULT_APPLICANT.items():
        state_key = f"inp_{key}"
        if state_key not in st.session_state:
            st.session_state[state_key] = value


def _navigate_to(page: str) -> None:
    """Callback to switch active sidebar page safely before widgets render."""
    if page in NAV_PAGES:
        st.session_state["nav_page"] = page


def _apply_profile(profile: dict[str, Any]) -> None:
    """Callback to populate form widgets with a selected input dictionary."""
    for key, value in profile.items():
        st.session_state[f"inp_{key}"] = value
    st.session_state.pop("last_prediction", None)
    st.session_state.pop("last_error", None)


def _check_another_application() -> None:
    """Callback to clear the last prediction and reset form for a new application."""
    st.session_state.pop("last_prediction", None)
    st.session_state.pop("last_error", None)
    for key, value in DEFAULT_APPLICANT.items():
        st.session_state[f"inp_{key}"] = value


def _render_sidebar(bundle: ModelBundle | None, load_error: str | None) -> str:
    """Render the compact dark navy sidebar with electric-blue active highlight."""
    with st.sidebar:
        if LOGO_PATH.is_file():
            col_logo, col_title = st.columns([1, 2.75], vertical_alignment="center")
            with col_logo:
                st.image(str(LOGO_PATH), width=46)
            with col_title:
                st.markdown(
                    f"""
<div style="line-height:1.2;">
<div class="lv-brand-name">{PROJECT_SHORT_TITLE}</div>
<div class="lv-brand-tag">Loan Approval Prediction</div>
</div>
""",
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                f"""
<div class="lv-brand">
<div class="lv-icon-badge blue">{ICONS['chart']}</div>
<div>
<div class="lv-brand-name">{PROJECT_SHORT_TITLE}</div>
<div class="lv-brand-tag">Loan Approval Prediction</div>
</div>
</div>
""",
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.markdown("<div class='lv-nav-label'>Navigation</div>", unsafe_allow_html=True)

        selected = st.radio(
            "Navigation",
            options=NAV_PAGES,
            key="nav_page",
            label_visibility="collapsed",
        )

        st.markdown("---")

        if bundle is not None:
            st.markdown(
                f"""
<div class="lv-status">
<div class="lv-status-head"><span class="lv-dot ok"></span>Model Ready</div>
<div>{SELECTED_ALGORITHM} &middot; {len(bundle.features)} inputs</div>
<div style="margin-top:3px;"><code>{bundle.model_path.name}</code></div>
</div>
""",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
<div class="lv-status">
<div class="lv-status-head"><span class="lv-dot err"></span>Model Unavailable</div>
<div>Unable to locate or read the saved model file.</div>
</div>
""",
                unsafe_allow_html=True,
            )
            if load_error:
                st.caption("Place the `.pkl` model file in the project folder and restart.")

        st.markdown(
            "<div style='font-size:0.72rem;color:#6B7C96;margin-top:1rem;line-height:1.45;'>"
            "Experimental ML predictions trained on synthetic Indian-context loan data. "
            "Not an official bank decision.</div>",
            unsafe_allow_html=True,
        )

    return selected


def render_home_page(bundle: ModelBundle | None) -> None:
    """Render the fintech-style Home page with hero, 3 info cards, and 3 steps."""
    hero_uri = _load_hero_art_data_uri()

    with st.container(border=True):
        hero_left, hero_right = st.columns([1.08, 1.0], vertical_alignment="center", gap="large")
        with hero_left:
            st.markdown(
                f"""
<div style="padding:0.55rem 0.25rem 0.35rem 0.25rem;">
<div class="lv-eyebrow">AI Loan Prediction</div>
<div style="font-size:2.38rem;font-weight:800;line-height:1.12;letter-spacing:-0.028em;color:#F5F7FC;margin:0 0 0.78rem 0;">
Loan Approval Prediction
</div>
<p style="font-size:1.01rem;line-height:1.62;color:#9BAAC0;max-width:460px;margin:0 0 1.2rem 0;">
{PROJECT_SUBTITLE}
</p>
</div>
""",
                unsafe_allow_html=True,
            )
            btn_col, _ = st.columns([1.25, 1.1])
            with btn_col:
                st.button(
                    "Predict Loan Approval",
                    type="primary",
                    icon=":material/arrow_forward:",
                    width="stretch",
                    on_click=_navigate_to,
                    args=("Loan Prediction",),
                )
            st.markdown(
                f"""
<div class="lv-hero-trust">
<span><i></i>16 Input Details</span>
<span><i></i>{EVALUATION_METRICS['ROC-AUC']:.2f}% ROC-AUC</span>
<span><i></i>Instant Predictions</span>
</div>
""",
                unsafe_allow_html=True,
            )

        with hero_right:
            if hero_uri:
                st.markdown(
                    f"""
<div class="lv-hero-art-wrap">
<img src="{hero_uri}" alt="Modern financial illustration featuring a house, coins, and an approval shield" />
</div>
""",
                    unsafe_allow_html=True,
                )

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    # Three information cards
    m1, m2, m3 = st.columns(3, gap="medium")
    with m1:
        render_home_metric_card(
            f"{DATASET_TOTAL_RECORDS:,}",
            "Dataset Records",
            icon_name="database",
            tone="blue",
        )
    with m2:
        render_home_metric_card(
            "Optimized XGBoost",
            "Model",
            icon_name="cpu",
            tone="cyan",
        )
    with m3:
        render_home_metric_card(
            f"{EVALUATION_METRICS['Accuracy']:.2f}%",
            "Model Accuracy",
            icon_name="target",
            tone="green",
        )

    st.markdown("<div style='height:1.15rem'></div>", unsafe_allow_html=True)

    # How It Works (3 clear steps)
    st.markdown("<div class='lv-section-label'>How It Works</div>", unsafe_allow_html=True)

    st.markdown(
        f"""
<div class="lv-steps-row">
<div class="lv-step-box">
<div class="lv-step-meta">
<div class="lv-icon-badge blue">{ICONS['file']}</div>
<span class="lv-step-idx">STEP 01</span>
</div>
<div class="lv-step-title">Enter Your Details</div>
<p class="lv-step-desc">Provide your personal, employment, financial, and loan information.</p>
</div>
<div class="lv-step-arrow">{ICONS['arrow_right']}</div>
<div class="lv-step-box">
<div class="lv-step-meta">
<div class="lv-icon-badge cyan">{ICONS['cpu']}</div>
<span class="lv-step-idx">STEP 02</span>
</div>
<div class="lv-step-title">AI Analyses Your Information</div>
<p class="lv-step-desc">Our trained XGBoost model evaluates your submitted application details.</p>
</div>
<div class="lv-step-arrow">{ICONS['arrow_right']}</div>
<div class="lv-step-box">
<div class="lv-step-meta">
<div class="lv-icon-badge green">{ICONS['shield']}</div>
<span class="lv-step-idx">STEP 03</span>
</div>
<div class="lv-step-title">Get Your Prediction</div>
<p class="lv-step-desc">See your predicted approval result and estimated probability immediately.</p>
</div>
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown(
        """
<div class="lv-disclaimer" style="margin-top:1.35rem;">
<b>Note:</b> This is an estimated prediction generated by our machine learning model using
synthetic Indian-context loan data. The final loan decision is made by the respective
financial institution.
</div>
""",
        unsafe_allow_html=True,
    )


def _render_prediction_result(bundle: ModelBundle, last: dict[str, Any]) -> None:
    """Render the prediction result card with circular approval probability indicator."""
    result = last["result"]
    applicant = last["applicant"]
    approved = bool(result["approved"])
    approval_pct = result["approval_probability"] * 100.0
    rejection_pct = result["rejection_probability"] * 100.0

    variant = "approved" if approved else "rejected"
    heading = "Loan Approval Predicted" if approved else "Loan Rejection Predicted"
    pill_text = "Approval Predicted" if approved else "Rejection Predicted"
    pill_icon = ICONS["check"] if approved else ICONS["alert"]

    summary_line = (
        "Based on the details you entered, our trained XGBoost model predicts a favorable likelihood of loan approval."
        if approved
        else "Based on the details you entered, our trained XGBoost model predicts a lower likelihood of loan approval."
    )

    st.markdown("<div class='lv-section-label'>Prediction Result</div>", unsafe_allow_html=True)

    col_card, col_ring = st.columns([1.45, 1], vertical_alignment="center")

    with col_card:
        combined_income = applicant["Applicant_Income"] + applicant["Coapplicant_Income"]
        st.markdown(
            f"""
<div class="lv-result-card {variant}">
<div class="lv-result-pill {variant}">{pill_icon}<span>{pill_text}</span></div>
<div class="lv-result-heading {variant}">{heading}</div>
<p class="lv-result-text">{summary_line}</p>
<div class="lv-result-stats">
<div class="lv-mini-stat">
<div class="lv-mini-stat-label">Approval Probability</div>
<div class="lv-mini-stat-val">{approval_pct:.2f}%</div>
</div>
<div class="lv-mini-stat">
<div class="lv-mini-stat-label">Rejection Probability</div>
<div class="lv-mini-stat-val">{rejection_pct:.2f}%</div>
</div>
<div class="lv-mini-stat">
<div class="lv-mini-stat-label">Combined Income</div>
<div class="lv-mini-stat-val">{format_inr(combined_income)}</div>
</div>
</div>
</div>
""",
            unsafe_allow_html=True,
        )

    with col_ring:
        with st.container(border=True):
            st.plotly_chart(
                build_probability_ring(result["approval_probability"], approved),
                width="stretch",
                config={"displayModeBar": False},
            )

    st.markdown(
        """
<div class="lv-disclaimer">
This is an estimated prediction generated by our machine learning model.
The final loan decision is made by the respective financial institution.
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    btn_col, _ = st.columns([1.35, 2.15])
    with btn_col:
        st.button(
            "Check Another Application",
            type="primary",
            icon=":material/refresh:",
            width="stretch",
            on_click=_check_another_application,
        )

    st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)

    with st.expander("Review Submitted Application Details"):
        rows_left = [
            ("Age", f"{applicant['Age']} years"),
            ("Marital Status", applicant["Marital_Status"]),
            ("Dependents", str(applicant["Dependents"])),
            ("Education Level", applicant["Education_Level"]),
            ("Employment Status", applicant["Employment_Status"]),
            ("Applicant Income", format_inr(applicant["Applicant_Income"])),
            ("Coapplicant Income", format_inr(applicant["Coapplicant_Income"])),
            ("Credit Score", str(applicant["Credit_Score"])),
        ]
        rows_right = [
            ("Existing Loans", str(applicant["Existing_Loans"])),
            ("DTI Ratio", f"{applicant['DTI_Ratio']:.3f}"),
            ("Savings", format_inr(applicant["Savings"])),
            ("Collateral Value", format_inr(applicant["Collateral_Value"])),
            ("Loan Amount", format_inr(applicant["Loan_Amount"])),
            ("Loan Term", str(applicant["Loan_Term"])),
            ("Loan Purpose", applicant["Loan_Purpose"]),
            ("Property Area", applicant["Property_Area"]),
        ]
        t1, t2 = st.columns(2)
        with t1:
            st.dataframe(
                pd.DataFrame(rows_left, columns=["Field", "Entered Value"]),
                hide_index=True,
                width="stretch",
            )
        with t2:
            st.dataframe(
                pd.DataFrame(rows_right, columns=["Field", "Entered Value"]),
                hide_index=True,
                width="stretch",
            )
        st.caption(
            f"All {len(bundle.features)} input details were processed in exact model order "
            f"using the saved preprocessor."
        )


def render_prediction_page(bundle: ModelBundle | None) -> None:
    """Render the user-friendly 4-section Loan Approval form and result view."""
    render_page_header(
        "Check Your Loan Approval",
        "Enter your information below to see your estimated loan approval result.",
    )

    if bundle is None:
        st.error(
            "The prediction model is currently unavailable. "
            "Please check that the saved model file is in the project folder and refresh the page."
        )
        return

    last = st.session_state.get("last_prediction")
    if last is not None:
        _render_prediction_result(bundle, last)
        return

    # Quick demo buttons & required-fields notice
    st.markdown(
        "<div style='font-size:0.81rem;color:#9BAAC0;margin-bottom:0.4rem;'>"
        "Fields marked with <b style='color:#27C8E8;'>*</b> are required. "
        "You can also try a sample profile below:</div>",
        unsafe_allow_html=True,
    )
    q1, q2, q3, _ = st.columns([1.15, 1.32, 0.95, 2.0])
    with q1:
        st.button(
            "Load Strong Sample",
            type="secondary",
            icon=":material/thumb_up:",
            width="stretch",
            on_click=_apply_profile,
            args=(SAMPLE_PROFILES["Strong Profile"],),
        )
    with q2:
        st.button(
            "Load Lower-Score Sample",
            type="secondary",
            icon=":material/tune:",
            width="stretch",
            on_click=_apply_profile,
            args=(SAMPLE_PROFILES["Lower-Score Profile"],),
        )
    with q3:
        st.button(
            "Reset Fields",
            type="secondary",
            icon=":material/restart_alt:",
            width="stretch",
            on_click=_apply_profile,
            args=(DEFAULT_APPLICANT,),
        )

    st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)

    last_error = st.session_state.get("last_error")
    if last_error:
        st.warning(f"Please review the following details before submitting:\n\n{last_error}")

    with st.form("loan_prediction_form", clear_on_submit=False, border=False):
        # Section 1: Personal Information
        with st.container(border=True):
            render_form_section_header(
                "Section 1",
                "Personal Information",
                "Basic details about the applicant.",
                icon_name="user",
                tone="blue",
            )
            p1, p2 = st.columns(2)
            with p1:
                age = st.number_input(
                    "Age *",
                    min_value=18,
                    max_value=100,
                    step=1,
                    key="inp_Age",
                    placeholder="e.g., 35",
                    help="Applicant's age in years (18 to 100).",
                )
                render_field_hint("Valid range: 18 to 100 years.")

                dependents = st.number_input(
                    "Dependents *",
                    min_value=0,
                    max_value=20,
                    step=1,
                    key="inp_Dependents",
                    placeholder="e.g., 1",
                    help="Number of people financially dependent on you.",
                )
                render_field_hint("Number of family members relying on your income.")

            with p2:
                marital_status = st.selectbox(
                    "Marital Status *",
                    options=CATEGORICAL_OPTIONS["Marital_Status"],
                    key="inp_Marital_Status",
                    help="Select your current marital status.",
                )
                render_field_hint("Options: Married or Single.")

                education_level = st.selectbox(
                    "Education Level *",
                    options=CATEGORICAL_OPTIONS["Education_Level"],
                    key="inp_Education_Level",
                    help="Select your education category.",
                )
                render_field_hint("Options: Graduate or Not Graduate.")

        # Section 2: Employment Information
        with st.container(border=True):
            render_form_section_header(
                "Section 2",
                "Employment Information",
                "Your current employment category.",
                icon_name="briefcase",
                tone="cyan",
            )
            e1, e2 = st.columns(2)
            with e1:
                employment_status = st.selectbox(
                    "Employment Status *",
                    options=CATEGORICAL_OPTIONS["Employment_Status"],
                    key="inp_Employment_Status",
                    help="Select the option that best matches your current employment.",
                )
                render_field_hint("Salaried, Self-employed, Contract, or Unemployed.")
            with e2:
                st.markdown(
                    """
<div style="background:#0D1729;border:1px solid rgba(155,170,192,0.14);border-radius:10px;padding:0.75rem 0.95rem;font-size:0.81rem;color:#9BAAC0;line-height:1.5;margin-top:0.45rem;">
<b style="color:#F5F7FC;">Helpful note:</b> Employment status helps the model understand your current source of earnings when estimating loan approval.
</div>
""",
                    unsafe_allow_html=True,
                )

        # Section 3: Financial Information
        with st.container(border=True):
            render_form_section_header(
                "Section 3",
                "Financial Information",
                "Monetary values use Indian Rupees (₹). Income period is kept neutral.",
                icon_name="wallet",
                tone="green",
            )
            f1, f2 = st.columns(2)
            with f1:
                applicant_income = st.number_input(
                    "Applicant Income (₹) *",
                    min_value=0.0,
                    max_value=1_000_000_000.0,
                    step=1000.0,
                    format="%.2f",
                    key="inp_Applicant_Income",
                    placeholder="e.g., 50000",
                    help="Primary applicant's income in Indian Rupees (₹). Enter using the same unit as the dataset.",
                )
                render_field_hint("Income in ₹ (monthly or annual unit not assumed).")

                credit_score = st.number_input(
                    "Credit Score *",
                    min_value=300,
                    max_value=900,
                    step=1,
                    key="inp_Credit_Score",
                    placeholder="e.g., 720",
                    help="A number reflecting your credit history and repayment record (300–900).",
                )
                render_field_hint("Reflects your credit history and repayment record (300–900).")

                dti_ratio = st.number_input(
                    "DTI Ratio *",
                    min_value=0.0,
                    max_value=5.0,
                    step=0.01,
                    format="%.3f",
                    key="inp_DTI_Ratio",
                    placeholder="e.g., 0.30",
                    help="Debt-to-Income ratio: the share of your income going toward debt payments (e.g., 0.30 means 30%).",
                )
                render_field_hint("Share of income going toward debt payments (e.g., 0.30 = 30%).")

                collateral_value = st.number_input(
                    "Collateral Value (₹) *",
                    min_value=0.0,
                    max_value=100_000_000_000.0,
                    step=10000.0,
                    format="%.2f",
                    key="inp_Collateral_Value",
                    placeholder="e.g., 1200000",
                    help="Estimated value of the property or asset offered as security for the loan.",
                )
                render_field_hint("Estimated value of the property or asset offered as security.")

            with f2:
                coapplicant_income = st.number_input(
                    "Coapplicant Income (₹) *",
                    min_value=0.0,
                    max_value=1_000_000_000.0,
                    step=1000.0,
                    format="%.2f",
                    key="inp_Coapplicant_Income",
                    placeholder="e.g., 15000",
                    help="Coapplicant's income in Indian Rupees (₹). Enter 0 if there is no coapplicant.",
                )
                render_field_hint("Enter 0 if applying without a coapplicant.")

                existing_loans = st.number_input(
                    "Existing Loans *",
                    min_value=0,
                    max_value=50,
                    step=1,
                    key="inp_Existing_Loans",
                    placeholder="e.g., 1",
                    help="Total number of active loans you currently have.",
                )
                render_field_hint("Number of active loans you currently have.")

                savings = st.number_input(
                    "Savings (₹) *",
                    min_value=0.0,
                    max_value=10_000_000_000.0,
                    step=5000.0,
                    format="%.2f",
                    key="inp_Savings",
                    placeholder="e.g., 50000",
                    help="Your available savings balance in Indian Rupees (₹).",
                )
                render_field_hint("Available savings balance in Indian Rupees (₹).")

        # Section 4: Loan Information
        with st.container(border=True):
            render_form_section_header(
                "Section 4",
                "Loan Information",
                "Details about the loan you are applying for.",
                icon_name="file",
                tone="blue",
            )
            l1, l2 = st.columns(2)
            with l1:
                loan_amount = st.number_input(
                    "Loan Amount (₹) *",
                    min_value=1.0,
                    max_value=10_000_000_000.0,
                    step=10000.0,
                    format="%.2f",
                    key="inp_Loan_Amount",
                    placeholder="e.g., 1200000",
                    help="Total loan amount requested in Indian Rupees (₹).",
                )
                render_field_hint("Requested amount in ₹ (must be greater than 0).")

                loan_purpose = st.selectbox(
                    "Loan Purpose *",
                    options=CATEGORICAL_OPTIONS["Loan_Purpose"],
                    key="inp_Loan_Purpose",
                    help="Reason for requesting the loan.",
                )
                render_field_hint("Business, Car, Education, Home, or Personal.")

            with l2:
                loan_term = st.number_input(
                    "Loan Term *",
                    min_value=1,
                    max_value=600,
                    step=1,
                    key="inp_Loan_Term",
                    placeholder="e.g., 60",
                    help="Repayment duration value. Unit (months or years) is kept neutral until confirmed from dataset documentation.",
                )
                render_field_hint("Repayment duration value (months or years unit not assumed).")

                property_area = st.selectbox(
                    "Property Area *",
                    options=CATEGORICAL_OPTIONS["Property_Area"],
                    key="inp_Property_Area",
                    help="Area type where the property is located.",
                )
                render_field_hint("Urban, Semiurban, or Rural.")

        st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)

        submitted = st.form_submit_button(
            "Predict Loan Approval",
            type="primary",
            icon=":material/analytics:",
            width="stretch",
        )

    if submitted:
        applicant_data = {
            "Applicant_Income": applicant_income,
            "Coapplicant_Income": coapplicant_income,
            "Employment_Status": employment_status,
            "Age": age,
            "Marital_Status": marital_status,
            "Dependents": dependents,
            "Credit_Score": credit_score,
            "Existing_Loans": existing_loans,
            "DTI_Ratio": dti_ratio,
            "Savings": savings,
            "Collateral_Value": collateral_value,
            "Loan_Amount": loan_amount,
            "Loan_Term": loan_term,
            "Loan_Purpose": loan_purpose,
            "Property_Area": property_area,
            "Education_Level": education_level,
        }

        try:
            with st.spinner("Analysing your application..."):
                result = predict_loan(bundle, applicant_data)
            st.session_state.pop("last_error", None)
            st.session_state["last_prediction"] = {
                "result": result,
                "applicant": applicant_data,
            }
            st.rerun()
        except PredictionError as exc:
            st.session_state.pop("last_prediction", None)
            st.session_state["last_error"] = str(exc)
            st.rerun()
        except Exception:
            st.session_state.pop("last_prediction", None)
            st.session_state["last_error"] = (
                "We could not complete the prediction for the values entered. "
                "Please check your entries and try again."
            )
            st.rerun()


def render_performance_page(bundle: ModelBundle | None) -> None:
    """Render the clear, attractive Model Performance page."""
    render_page_header(
        "Model Performance",
        f"Actual test evaluation results for {SELECTED_ALGORITHM} on {TEST_SET_RECORDS:,} test applications.",
    )

    r1 = st.columns(3)
    r2 = st.columns(3)
    cards = [
        ("Accuracy", f"{EVALUATION_METRICS['Accuracy']:.2f}%", "Overall correct predictions", "target", "blue"),
        ("Precision", f"{EVALUATION_METRICS['Precision']:.2f}%", "Correct predicted approvals", "check", "cyan"),
        ("Recall", f"{EVALUATION_METRICS['Recall']:.2f}%", "Actual approvals found", "activity", "cyan"),
        ("F1-score", f"{EVALUATION_METRICS['F1-score']:.2f}%", "Balance of precision and recall", "scale", "blue"),
        ("ROC-AUC", f"{EVALUATION_METRICS['ROC-AUC']:.2f}%", "Class separation quality", "chart", "green"),
        ("Balanced Accuracy", f"{EVALUATION_METRICS['Balanced Accuracy']:.2f}%", "Average across both outcomes", "shield", "green"),
    ]
    for col, (lbl, val, sub, ico, tone) in zip((*r1, *r2), cards):
        with col:
            render_kpi_card(lbl, val, sub, icon_name=ico, tone=tone)

    st.markdown("<div style='height:0.85rem'></div>", unsafe_allow_html=True)

    c1, c2 = st.columns([1.05, 1])
    with c1:
        with st.container(border=True):
            st.plotly_chart(
                build_confusion_matrix_chart(),
                width="stretch",
                config={"displayModeBar": False},
            )
    with c2:
        with st.container(border=True):
            st.plotly_chart(
                build_metrics_bar_chart(),
                width="stretch",
                config={"displayModeBar": False},
            )

    specificity = TN / (TN + FP) * 100.0
    st.markdown("<div class='lv-section-label'>Confusion Matrix Summary</div>", unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("True Negatives (TN)", f"{TN:,}", help="Correctly predicted rejections")
    with m2:
        st.metric("False Positives (FP)", f"{FP:,}", help="Rejections predicted as approvals")
    with m3:
        st.metric("False Negatives (FN)", f"{FN:,}", help="Approvals predicted as rejections")
    with m4:
        st.metric("True Positives (TP)", f"{TP:,}", help="Correctly predicted approvals")

    st.caption(
        f"Total test records: {TEST_SET_RECORDS:,} · "
        f"Correctly identified rejections: {specificity:.2f}%"
    )

    st.markdown(
        "<div class='lv-section-label'>What Each Metric Means in Simple English</div>",
        unsafe_allow_html=True,
    )
    explains = [
        ("Accuracy", "89.29%", "Out of every 100 test applications, the model gives the right answer about 89 times."),
        ("Precision", "84.08%", "When the model predicts approval, it is correct about 84% of the time."),
        ("Recall", "79.29%", "Out of all actually approved applications, the model identifies about 79%."),
        ("F1-score", "81.62%", "Combines precision and recall into a single balanced measure."),
        ("ROC-AUC", "95.72%", "Shows how well the model separates approved applications from rejected ones."),
        ("Balanced Accuracy", "86.43%", "Gives equal weight to accuracy on both approved and rejected applications."),
    ]
    er1 = st.columns(3)
    er2 = st.columns(3)
    for col, (title, score, desc) in zip((*er1, *er2), explains):
        with col:
            st.markdown(
                f"""
<div class="lv-explain-item">
<div class="lv-explain-head">{title} &middot; <span>{score}</span></div>
<div class="lv-explain-body">{desc}</div>
</div>
""",
                unsafe_allow_html=True,
            )

    if bundle is not None:
        meta = get_model_metadata(bundle)
        imp_df = meta["feature_importance_df"]
        st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='lv-section-label'>Saved Model Details</div>",
            unsafe_allow_html=True,
        )
        left, right = st.columns([1.45, 1])
        with left:
            with st.container(border=True):
                if not imp_df.empty:
                    st.plotly_chart(
                        build_feature_importance_chart(imp_df, top_n=10),
                        width="stretch",
                        config={"displayModeBar": False},
                    )
                else:
                    st.info("Feature importance values are not available in this model file.")
        with right:
            hp = meta["hyperparameters"]
            rows = [
                ("Algorithm", meta["algorithm"]),
                ("Boosted Trees", str(meta["num_boosted_rounds"])),
                ("Learning Rate", str(hp.get("learning_rate"))),
                ("Max Depth", str(hp.get("max_depth"))),
                ("Subsample", str(hp.get("subsample"))),
                ("Colsample by Tree", str(hp.get("colsample_bytree"))),
                ("Tree Method", str(hp.get("tree_method"))),
                ("Objective", str(meta["objective"])),
                ("Base Score", str(meta["base_score"])),
                ("Inputs → Encoded", f"{meta['num_input_features']} → {meta['num_transformed_features']}"),
                ("Model Size", f"{meta['file_size_mb']} MB"),
            ]
            with st.container(border=True):
                st.markdown(
                    "<div style='font-size:0.9rem;font-weight:600;color:#F5F7FC;margin-bottom:0.55rem;'>"
                    "Saved Model Settings</div>",
                    unsafe_allow_html=True,
                )
                st.dataframe(
                    pd.DataFrame(rows, columns=["Setting", "Value"]),
                    hide_index=True,
                    width="stretch",
                )


def render_about_page(bundle: ModelBundle | None) -> None:
    """Render the clean, concise About Project page matching the requested copy."""
    render_page_header(
        "About Project",
        "Simple overview of the system, dataset, algorithms, and evaluation results.",
    )

    st.markdown(
        f"""
<div class="lv-card">
<div class="lv-card-title">{ICONS['spark']}<span>About {PROJECT_SHORT_TITLE}</span></div>
<p class="lv-card-text">
{PROJECT_SHORT_TITLE} is a machine learning-based application designed to predict loan approval
outcomes using applicant information.
</p>
<p class="lv-card-text" style="margin-top:0.55rem;">
The system analyses personal, employment, financial and loan-related details to estimate
whether a loan application may be approved or rejected.
</p>
</div>
""",
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"""
<div class="lv-card">
<div class="lv-card-title">{ICONS['target']}<span>Project Objective</span></div>
<p class="lv-card-text">
The main objective of this project is to develop an intelligent system that can analyse
loan applications and provide quick, data-based approval predictions.
</p>
</div>
""",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
<div class="lv-card">
<div class="lv-card-title">{ICONS['database']}<span>Dataset</span></div>
<p class="lv-card-text">
The project uses a dataset containing <b>1,000,000 synthetic Indian-context loan application
records</b> with Indian Rupee-based financial values. The dataset includes information such as
applicant income, credit score, employment status, savings, loan amount and loan purpose.
</p>
</div>
""",
            unsafe_allow_html=True,
        )

    a1, a2 = st.columns(2)
    with a1:
        st.markdown(
            f"""
<div class="lv-card">
<div class="lv-card-title">{ICONS['scale']}<span>Machine Learning Algorithms</span></div>
<p class="lv-card-text">We trained and compared five machine learning algorithms:</p>
<ol class="lv-list">
<li>Logistic Regression</li>
<li>Decision Tree</li>
<li>Random Forest</li>
<li>AdaBoost</li>
<li>XGBoost</li>
</ol>
</div>
""",
            unsafe_allow_html=True,
        )
    with a2:
        st.markdown(
            f"""
<div class="lv-card">
<div class="lv-card-title">{ICONS['cpu']}<span>Selected Model</span></div>
<p class="lv-card-text">
<b>Optimized XGBoost</b> was selected because it achieved the best overall performance
among the compared models on our test evaluation.
</p>
<div style="margin-top:0.85rem;font-size:0.86rem;font-weight:600;color:#F5F7FC;">Model Performance</div>
<ul class="lv-list" style="margin-top:0.3rem;">
<li>Accuracy: <b>89.29%</b></li>
<li>Precision: <b>84.08%</b></li>
<li>Recall: <b>79.29%</b></li>
<li>F1-score: <b>81.62%</b></li>
<li>ROC-AUC: <b>95.72%</b></li>
</ul>
</div>
""",
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
<div class="lv-card">
<div class="lv-card-title">{ICONS['file']}<span>How the System Works</span></div>
<ol class="lv-list">
<li>The applicant enters the required information.</li>
<li>The system processes the entered information.</li>
<li>The trained machine learning model analyses the application.</li>
<li>The application displays the predicted outcome and estimated approval probability.</li>
</ol>
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
<div class="lv-disclaimer">
<b>Project Disclaimer:</b> The application provides experimental machine learning predictions
based on synthetic training data. It does not guarantee actual loan approval or replace
the decision of a bank or financial institution.
</div>
""",
        unsafe_allow_html=True,
    )


def main() -> None:
    """Application entry point."""
    _init_state()

    bundle: ModelBundle | None = None
    load_error: str | None = None
    try:
        bundle = get_cached_model_bundle()
    except ModelLoadError as exc:
        load_error = str(exc)

    selected_page = _render_sidebar(bundle, load_error)

    render_topbar(bundle is not None)

    if selected_page == "Home":
        render_home_page(bundle)
    elif selected_page == "Loan Prediction":
        render_prediction_page(bundle)
    elif selected_page == "Model Performance":
        render_performance_page(bundle)
    elif selected_page == "About Project":
        render_about_page(bundle)

    st.markdown(
        f"""
<div class="lv-footer">
{PROJECT_SHORT_TITLE} &bull; {PROJECT_TITLE} &bull; Built with Python, Streamlit, Scikit-learn, XGBoost &amp; Plotly
</div>
""",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()

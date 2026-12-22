"""Read-only loader, validator, and inference interface for the saved model.

Loads the user's pre-trained Colab model file strictly without modifying,
retraining, or replacing it. Includes narrow in-memory compatibility bridges
only when needed for cross-version/cross-platform unpickling:
  1. Supplies `_RemainderColsList` for scikit-learn 1.6.x ColumnTransformer
     artifacts loaded under scikit-learn >= 1.7.
  2. Maps `SimpleImputer._fit_dtype` -> `_fill_dtype` if missing.
  3. Loads the embedded UBJSON `Model{...}` section via `Booster.load_model`
     if `XGBoosterUnserializeFromBuffer` fails on cross-OS serialized buffers.
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn.compose._column_transformer as _ct_module
import xgboost as xgb

from constants import (
    CATEGORICAL_OPTIONS,
    EXPECTED_FEATURES,
    FEATURE_DISPLAY_NAMES,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_CANDIDATES = (
    BASE_DIR / "loan_approval_model.pkl",
    BASE_DIR / "loan_approval_model (3).pkl",
)


class ModelLoadError(RuntimeError):
    """Raised when the saved model artifact cannot be found or loaded."""


class PredictionError(RuntimeError):
    """Raised when input validation or model inference fails."""


@dataclass(frozen=True)
class ModelBundle:
    """Validated container around the saved model artifact."""

    model: Any
    preprocessor: Any
    features: list[str]
    model_path: Path
    compat_notes: list[str]


def find_model_path(explicit_path: str | Path | None = None) -> Path:
    """Locate the existing trained model file without creating or renaming it."""
    if explicit_path is not None:
        candidate = Path(explicit_path)
        if candidate.is_file():
            return candidate
        raise ModelLoadError(f"Configured model file not found: {candidate}")

    for candidate in MODEL_CANDIDATES:
        if candidate.is_file():
            return candidate

    # Fallback: check for any loan_approval_model*.pkl in the project folder
    matches = sorted(BASE_DIR.glob("loan_approval_model*.pkl"))
    if matches:
        return matches[0]

    searched = ", ".join(p.name for p in MODEL_CANDIDATES)
    raise ModelLoadError(
        f"Saved model file not found. Expected one of: {searched} "
        f"in {BASE_DIR}"
    )


def _ensure_sklearn_remainder_shim(notes: list[str]) -> None:
    """Register `_RemainderColsList` in memory if absent in this sklearn version."""
    if not hasattr(_ct_module, "_RemainderColsList"):
        class _RemainderColsList(list):
            """In-memory compatibility shim for scikit-learn 1.6.x pickles."""

        _ct_module._RemainderColsList = _RemainderColsList
        notes.append(
            "Applied in-memory scikit-learn ColumnTransformer compatibility shim "
            "(_RemainderColsList) for 1.6.x artifact."
        )


def _patch_imputers_in_memory(preprocessor: Any, notes: list[str]) -> None:
    """Ensure unpickled SimpleImputer exposes `_fill_dtype` on newer sklearn."""
    patched = False
    transformers = getattr(preprocessor, "transformers_", [])
    for _, transformer, _ in transformers:
        steps = getattr(transformer, "named_steps", None)
        if not steps:
            continue
        for step in steps.values():
            if (
                step.__class__.__name__ == "SimpleImputer"
                and not hasattr(step, "_fill_dtype")
                and hasattr(step, "_fit_dtype")
            ):
                step._fill_dtype = step._fit_dtype
                patched = True

    if patched:
        notes.append(
            "Applied in-memory SimpleImputer compatibility attribute (_fill_dtype)."
        )


def _extract_ubjson_model_slice(buffer: bytes) -> bytes:
    """Extract the embedded `Model{...}` UBJSON object from a Booster buffer."""
    marker = b"Model{"
    idx = buffer.find(marker)
    if idx == -1 or not buffer.endswith(b"}"):
        raise ModelLoadError(
            "Unable to locate embedded UBJSON Model object inside Booster buffer."
        )
    # Start at '{' right after 'Model', exclude the outer closing '}'
    return buffer[idx + 5 : -1]


def load_model_bundle(explicit_path: str | Path | None = None) -> ModelBundle:
    """Load and validate the saved joblib dictionary without modifying the file."""
    model_path = find_model_path(explicit_path)
    compat_notes: list[str] = []

    _ensure_sklearn_remainder_shim(compat_notes)

    orig_setstate = xgb.Booster.__setstate__
    used_booster_compat = False

    def _compat_setstate(self: xgb.Booster, state: Any) -> None:
        nonlocal used_booster_compat
        try:
            orig_setstate(self, state)
        except xgb.core.XGBoostError as exc:
            if not isinstance(state, dict) or "handle" not in state:
                raise exc
            model_slice = _extract_ubjson_model_slice(bytes(state["handle"]))
            self.__init__()
            self.load_model(bytearray(model_slice))
            used_booster_compat = True

    xgb.Booster.__setstate__ = _compat_setstate
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            artifact = joblib.load(model_path)
    except ModelLoadError:
        raise
    except Exception as exc:
        raise ModelLoadError(
            f"Failed to load model file '{model_path.name}': {exc}"
        ) from exc
    finally:
        xgb.Booster.__setstate__ = orig_setstate

    if used_booster_compat:
        compat_notes.append(
            "Loaded embedded XGBoost UBJSON Model buffer directly via Booster.load_model() "
            "without altering the saved file."
        )

    if not isinstance(artifact, dict):
        raise ModelLoadError(
            f"Expected a dictionary in '{model_path.name}', got {type(artifact).__name__}."
        )

    required_keys = {"model", "preprocessor", "features"}
    missing_keys = required_keys.difference(artifact.keys())
    if missing_keys:
        raise ModelLoadError(
            f"Model artifact is missing required keys: {sorted(missing_keys)}"
        )

    model = artifact["model"]
    preprocessor = artifact["preprocessor"]
    features = [str(f) for f in artifact["features"]]

    if len(features) != len(EXPECTED_FEATURES):
        raise ModelLoadError(
            f"Expected {len(EXPECTED_FEATURES)} features, found {len(features)}."
        )

    if not hasattr(preprocessor, "transform"):
        raise ModelLoadError("Loaded preprocessor does not expose a transform() method.")
    if not hasattr(model, "predict") or not hasattr(model, "predict_proba"):
        raise ModelLoadError(
            "Loaded model does not expose predict() and predict_proba() methods."
        )

    _patch_imputers_in_memory(preprocessor, compat_notes)

    return ModelBundle(
        model=model,
        preprocessor=preprocessor,
        features=features,
        model_path=model_path,
        compat_notes=compat_notes,
    )


def validate_applicant_inputs(data: dict[str, Any]) -> list[str]:
    """Validate all 16 applicant inputs and return a list of clear error messages."""
    errors: list[str] = []

    missing = [f for f in EXPECTED_FEATURES if f not in data or data[f] is None]
    if missing:
        errors.append(f"Missing required fields: {', '.join(missing)}")
        return errors

    numeric_rules = {
        "Applicant_Income": (0.0, 1e10, "Applicant Income"),
        "Coapplicant_Income": (0.0, 1e10, "Coapplicant Income"),
        "Age": (18, 100, "Age"),
        "Dependents": (0, 20, "Dependents"),
        "Credit_Score": (300, 900, "Credit Score"),
        "Existing_Loans": (0, 50, "Existing Loans"),
        "DTI_Ratio": (0.0, 5.0, "DTI Ratio"),
        "Savings": (0.0, 1e11, "Savings"),
        "Collateral_Value": (0.0, 1e12, "Collateral Value"),
        "Loan_Amount": (1.0, 1e11, "Loan Amount"),
        "Loan_Term": (1, 600, "Loan Term"),
    }

    for field, (low, high, label) in numeric_rules.items():
        val = data[field]
        if isinstance(val, bool):
            errors.append(f"{label} must be a valid number.")
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            errors.append(f"{label} must be a valid number.")
            continue

        if math.isnan(fval) or math.isinf(fval):
            errors.append(f"{label} must be a finite number.")
            continue
        if fval < low or fval > high:
            if field == "Loan_Amount" and fval <= 0:
                errors.append("Loan Amount must be greater than ₹0.")
            elif field == "Loan_Term" and fval <= 0:
                errors.append("Loan Term must be greater than 0.")
            elif field == "Credit_Score":
                errors.append("Credit Score must be between 300 and 900.")
            elif field == "Age":
                errors.append("Age must be between 18 and 100.")
            elif field == "DTI_Ratio":
                errors.append("DTI Ratio must be between 0.00 and 5.00.")
            else:
                errors.append(f"{label} must be between {low:g} and {high:g}.")

    for field, allowed in CATEGORICAL_OPTIONS.items():
        val = str(data[field]).strip()
        if val not in allowed:
            errors.append(
                f"{field.replace('_', ' ')} must be one of: {', '.join(allowed)}."
            )

    return errors


def predict_loan(bundle: ModelBundle, applicant_data: dict[str, Any]) -> dict[str, Any]:
    """Run validation, preprocessing, and real XGBoost prediction for one applicant."""
    errors = validate_applicant_inputs(applicant_data)
    if errors:
        raise PredictionError("\n".join(errors))

    try:
        # Enforce the EXACT column names and feature order stored in the saved artifact
        ordered_row = {col: applicant_data[col] for col in bundle.features}
        input_df = pd.DataFrame([ordered_row], columns=bundle.features)

        # Pass through the already fitted preprocessor
        transformed = bundle.preprocessor.transform(input_df)

        # Run actual saved XGBoost classifier
        pred_raw = bundle.model.predict(transformed)
        proba_raw = bundle.model.predict_proba(transformed)[0]

        classes = list(getattr(bundle.model, "classes_", [0, 1]))
        if 1 in classes:
            pos_idx = classes.index(1)
            neg_idx = classes.index(0) if 0 in classes else (1 - pos_idx)
        else:
            pos_idx = 1 if len(proba_raw) > 1 else 0
            neg_idx = 0

        predicted_class = int(pred_raw[0])
        approval_prob = float(np.clip(proba_raw[pos_idx], 0.0, 1.0))
        rejection_prob = float(np.clip(proba_raw[neg_idx], 0.0, 1.0))

        return {
            "predicted_class": predicted_class,
            "approved": predicted_class == 1,
            "label": "Loan Approved" if predicted_class == 1 else "Loan Rejected",
            "approval_probability": approval_prob,
            "rejection_probability": rejection_prob,
            "input_df": input_df,
            "transformed_shape": tuple(transformed.shape),
        }
    except PredictionError:
        raise
    except Exception as exc:
        raise PredictionError(f"Prediction failed unexpectedly: {exc}") from exc


def get_model_metadata(bundle: ModelBundle) -> dict[str, Any]:
    """Extract genuine hyperparameters and gain importances from the loaded model."""
    model = bundle.model
    booster = model.get_booster()
    params = model.get_params() if hasattr(model, "get_params") else {}

    cfg = {}
    try:
        cfg = json.loads(booster.save_config())
    except Exception:
        cfg = {}

    learner_param = cfg.get("learner", {}).get("learner_model_param", {})
    obj_cfg = cfg.get("learner", {}).get("objective", {})

    # Extract real gain-based feature importances mapped back to readable names
    transformed_names: list[str] = []
    try:
        transformed_names = list(bundle.preprocessor.get_feature_names_out())
    except Exception:
        transformed_names = []

    gain_scores = {}
    try:
        gain_scores = booster.get_score(importance_type="gain")
    except Exception:
        gain_scores = {}

    importance_rows = []
    total_gain = sum(gain_scores.values()) or 1.0
    for key, score in gain_scores.items():
        if key.startswith("f") and key[1:].isdigit():
            idx = int(key[1:])
            raw_name = transformed_names[idx] if idx < len(transformed_names) else key
        else:
            raw_name = key
        display_name = FEATURE_DISPLAY_NAMES.get(raw_name, raw_name)
        importance_rows.append(
            {
                "Feature": display_name,
                "Raw_Feature": raw_name,
                "Gain": round(float(score), 2),
                "Relative_Importance_Pct": round(100.0 * float(score) / total_gain, 2),
            }
        )

    importance_df = pd.DataFrame(importance_rows)
    if not importance_df.empty:
        importance_df = importance_df.sort_values(
            by="Gain", ascending=False
        ).reset_index(drop=True)

    return {
        "model_file": bundle.model_path.name,
        "file_size_mb": round(bundle.model_path.stat().st_size / (1024 * 1024), 2),
        "algorithm": type(model).__name__,
        "num_boosted_rounds": booster.num_boosted_rounds(),
        "num_input_features": len(bundle.features),
        "num_transformed_features": int(
            learner_param.get("num_feature", booster.num_features())
        ),
        "objective": obj_cfg.get("name", params.get("objective", "binary:logistic")),
        "base_score": learner_param.get("base_score", "N/A"),
        "classes": [int(c) for c in getattr(model, "classes_", [0, 1])],
        "hyperparameters": {
            "n_estimators": params.get("n_estimators"),
            "learning_rate": params.get("learning_rate"),
            "max_depth": params.get("max_depth"),
            "subsample": params.get("subsample"),
            "colsample_bytree": params.get("colsample_bytree"),
            "tree_method": params.get("tree_method"),
            "objective": params.get("objective"),
            "random_state": params.get("random_state"),
        },
        "feature_importance_df": importance_df,
    }

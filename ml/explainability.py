"""SHAP global and local explainability engine for RAKSHAK AI."""
from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import shap

from ml.config import (
    BACKGROUND_SAMPLE_PATH,
    CHAMPION_MODEL_PATH,
    FEATURE_IMPORTANCE_JSON,
    MODEL_METADATA_JSON,
    SEVERITY_ORDER,
)


def _humanize_feature_name(raw_name: str) -> str:
    """Turn one-hot encoded column names into readable labels."""
    return raw_name.replace("_", " ").title()


def compute_global_shap_importance(max_samples: int = 250) -> dict[str, Any]:
    """Compute global SHAP feature importance on held-out real STATS19 rows."""
    model = joblib.load(CHAMPION_MODEL_PATH)
    bg_bundle = joblib.load(BACKGROUND_SAMPLE_PATH)
    metadata = json.loads(MODEL_METADATA_JSON.read_text(encoding="utf-8"))

    X_eval = bg_bundle["X_test_sample"][:max_samples]
    feature_names: list[str] = bg_bundle["feature_names"]
    method_used = "SHAP TreeExplainer"

    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_eval)
    except Exception:
        method_used = "SHAP KernelExplainer"
        bg = bg_bundle["X_background"][:40]
        explainer = shap.KernelExplainer(model.predict_proba, bg)
        shap_values = explainer.shap_values(X_eval[:60], nsamples=60)
        X_eval = X_eval[:60]

    # Normalize SHAP output shape to list of 3 arrays of (n_samples, n_features)
    if isinstance(shap_values, list):
        sv_list = [np.asarray(arr) for arr in shap_values]
    else:
        arr = np.asarray(shap_values)
        if arr.ndim == 3:
            sv_list = [arr[:, :, i] for i in range(arr.shape[2])]
        else:
            sv_list = [arr]

    mean_abs_per_class = [np.mean(np.abs(sv), axis=0) for sv in sv_list]
    overall_mean_abs = np.mean(np.stack(mean_abs_per_class, axis=0), axis=0)

    top_idx = np.argsort(overall_mean_abs)[::-1][:25]
    top_features = []
    for idx in top_idx:
        feat_name = feature_names[int(idx)]
        entry: dict[str, Any] = {
            "feature": feat_name,
            "label": _humanize_feature_name(feat_name),
            "importance": round(float(overall_mean_abs[idx]), 5),
        }
        for c_idx, c_name in enumerate(SEVERITY_ORDER):
            if c_idx < len(mean_abs_per_class):
                entry[f"shap_{c_name.lower()}"] = round(float(mean_abs_per_class[c_idx][idx]), 5)
        top_features.append(entry)

    # Also extract native model feature_importances_ when available
    native_importance = []
    if hasattr(model, "feature_importances_"):
        fi = np.asarray(model.feature_importances_, dtype=float)
        fi_sum = fi.sum() or 1.0
        fi_norm = fi / fi_sum
        n_idx = np.argsort(fi_norm)[::-1][:20]
        native_importance = [
            {
                "feature": feature_names[int(i)],
                "label": _humanize_feature_name(feature_names[int(i)]),
                "importance": round(float(fi_norm[i]), 5),
            }
            for i in n_idx
        ]

    # Aggregate importance back to original unencoded feature groups
    cat_cols = metadata["categorical_features"]
    num_cols = metadata["numeric_features"]
    group_scores: dict[str, float] = {}
    for fname, score in zip(feature_names, overall_mean_abs):
        matched = None
        if fname in num_cols:
            matched = fname
        else:
            for cc in cat_cols:
                if fname.startswith(cc + "_"):
                    matched = cc
                    break
        key = matched or fname
        group_scores[key] = group_scores.get(key, 0.0) + float(score)

    grouped_features = [
        {"feature": k, "label": _humanize_feature_name(k), "importance": round(v, 5)}
        for k, v in sorted(group_scores.items(), key=lambda x: x[1], reverse=True)
    ]

    payload = {
        "champion_model": metadata["champion_model"],
        "method": method_used,
        "samples_explained": int(len(X_eval)),
        "top_encoded_features": top_features,
        "grouped_features": grouped_features[:18],
        "native_model_importance": native_importance,
        "causation_disclaimer": (
            "SHAP values quantify statistical model attribution and feature correlation within "
            "the UK DfT STATS19 2023 dataset. They explain why the model adjusted its predicted "
            "probabilities, NOT direct physical causation."
        ),
    }
    FEATURE_IMPORTANCE_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Global SHAP importance saved ({method_used}, top feature: {grouped_features[0]['label']})")
    return payload


def explain_single_row(
    model: Any,
    explainer: Any,
    x_transformed: np.ndarray,
    feature_names: list[str],
    predicted_class_idx: int,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Compute local positive/negative SHAP feature contributions for a single prediction."""
    try:
        sv = explainer.shap_values(x_transformed)
        if isinstance(sv, list):
            class_sv = np.asarray(sv[predicted_class_idx])[0]
        else:
            arr = np.asarray(sv)
            if arr.ndim == 3:
                class_sv = arr[0, :, predicted_class_idx]
            else:
                class_sv = arr[0]
    except Exception:
        return []

    order = np.argsort(np.abs(class_sv))[::-1][:top_k]
    contributions = []
    for i in order:
        val = float(class_sv[int(i)])
        if abs(val) < 1e-6:
            continue
        fname = feature_names[int(i)]
        contributions.append({
            "feature": fname,
            "label": _humanize_feature_name(fname),
            "contribution": round(val, 4),
            "direction": "increases_risk" if val > 0 else "decreases_risk",
        })
    return contributions


if __name__ == "__main__":
    compute_global_shap_importance()

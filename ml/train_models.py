"""Train, cross-validate, tune, evaluate, and serialize 9 classical ML classifiers."""
from __future__ import annotations

import json
import time
import warnings
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from ml.config import (
    ALL_MODEL_FEATURES,
    BACKGROUND_SAMPLE_PATH,
    CATEGORICAL_FEATURES,
    CHAMPION_MODEL_PATH,
    CLEAN_DATA_CSV,
    EXCLUDED_LEAKAGE_COLUMNS,
    FIGURES_DIR,
    MODEL_COMPARISON_JSON,
    MODEL_METADATA_JSON,
    MODELS_DIR,
    NUMERIC_FEATURES,
    PREPROCESSOR_PATH,
    RANDOM_STATE,
    SEVERITY_ORDER,
    SEVERITY_TO_INT,
)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")


def build_preprocessor() -> ColumnTransformer:
    """Create scikit-learn ColumnTransformer with imputation, scaling, and one-hot encoding."""
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> dict[str, Any]:
    """Compute comprehensive multi-class evaluation metrics focused on severe-accident detection."""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    y_proba = np.asarray(y_proba)
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    p_macro, r_macro, _, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    p_wt, r_wt, _, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)

    try:
        auc_ovr = float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro"))
    except Exception:
        auc_ovr = 0.0

    # Binary Severe (Serious + Fatal = 1,2) vs Slight (0) ROC-AUC
    y_severe_bin = (y_true >= 1).astype(int)
    p_severe = np.clip(y_proba[:, 1] + y_proba[:, 2], 0.0, 1.0)
    try:
        severe_auc = float(roc_auc_score(y_severe_bin, p_severe))
    except Exception:
        severe_auc = 0.0

    try:
        ll = float(log_loss(y_true, np.clip(y_proba, 1e-6, 1 - 1e-6), labels=[0, 1, 2]))
    except Exception:
        ll = 0.0

    p_cls, r_cls, f_cls, sup_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], zero_division=0
    )
    per_class = {}
    for i, label in enumerate(SEVERITY_ORDER):
        per_class[label] = {
            "precision": round(float(p_cls[i]), 4),
            "recall": round(float(r_cls[i]), 4),
            "f1_score": round(float(f_cls[i]), 4),
            "support": int(sup_cls[i]),
        }

    # Recall specifically on Serious + Fatal combined
    y_pred_severe = (y_pred >= 1).astype(int)
    severe_recall = float(((y_pred_severe == 1) & (y_severe_bin == 1)).sum() / max(1, (y_severe_bin == 1).sum()))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()

    return {
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "macro_precision": round(float(p_macro), 4),
        "macro_recall": round(float(r_macro), 4),
        "weighted_precision": round(float(p_wt), 4),
        "weighted_recall": round(float(r_wt), 4),
        "roc_auc_ovr": round(auc_ovr, 4),
        "severe_or_fatal_roc_auc": round(severe_auc, 4),
        "severe_recall": round(severe_recall, 4),
        "log_loss": round(ll, 4),
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def _selection_score(m: dict[str, Any]) -> float:
    """Balanced model selection prioritizing Macro F1 + Severe-class AUC + Fatal/Serious recall."""
    return (
        0.45 * m["macro_f1"]
        + 0.30 * m["severe_or_fatal_roc_auc"]
        + 0.15 * m["severe_recall"]
        + 0.10 * m["weighted_f1"]
    )


def _get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    names = list(NUMERIC_FEATURES)
    cat_encoder: OneHotEncoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
    names.extend(cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES).tolist())
    return names


def train_all_classical_models(sample_size: int = 30000) -> dict[str, Any]:
    """Train, cross-validate, tune, and compare all 9 mandatory classical ML algorithms."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CLEAN_DATA_CSV)
    full_rows = int(len(df))

    # Stratified sample for fast, reproducible multi-model CV benchmarking on CPU
    if len(df) > sample_size:
        df_model, _ = train_test_split(
            df,
            train_size=sample_size,
            stratify=df["accident_severity"],
            random_state=RANDOM_STATE,
        )
        df_model = df_model.reset_index(drop=True)
    else:
        df_model = df.copy()

    X = df_model[ALL_MODEL_FEATURES].copy()
    y = df_model["accident_severity"].map(SEVERITY_TO_INT).to_numpy()

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    print(f"Full cleaned dataset: {full_rows:,} | Modeling sample: {len(df_model):,} (train={len(X_train_raw):,}, test={len(X_test_raw):,})")
    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)
    feature_names = _get_feature_names(preprocessor)
    print(f"Preprocessed feature count: {X_train.shape[1]}")

    # Class imbalance handling: compute balanced sample weights & SMOTE-resampled copy for benchmark demo
    classes, counts = np.unique(y_train, return_counts=True)
    total_tr = len(y_train)
    class_weight_dict = {int(c): float(total_tr / (len(classes) * cnt)) for c, cnt in zip(classes, counts)}
    sample_weights_train = np.array([class_weight_dict[int(yi)] for yi in y_train])

    print("Applying SMOTE (imbalanced-learn) on training fold subset for class-imbalance comparison...")
    smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=5)
    # Limit SMOTE source to 12,000 stratified rows so distance search stays quick
    X_sm_src, _, y_sm_src, _ = train_test_split(X_train, y_train, train_size=min(12000, len(y_train) - 1), stratify=y_train, random_state=RANDOM_STATE)
    X_train_smote, y_train_smote = smote.fit_resample(X_sm_src, y_sm_src)
    print(f"SMOTE balanced counts: {dict(zip(*[x.tolist() for x in np.unique(y_train_smote, return_counts=True)]))}")

    # Define all 9 mandatory classical ML models
    model_defs: list[tuple[str, str, Any, str]] = [
        ("Logistic Regression", "Linear", LogisticRegression(max_iter=1000, class_weight="balanced", C=0.8, random_state=RANDOM_STATE), "class_weight"),
        ("Decision Tree", "Tree", DecisionTreeClassifier(max_depth=10, min_samples_leaf=20, class_weight="balanced", random_state=RANDOM_STATE), "class_weight"),
        ("Random Forest", "Ensemble (Bagging)", RandomForestClassifier(n_estimators=220, max_depth=16, min_samples_leaf=8, class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE), "class_weight"),
        ("Gradient Boosting", "Ensemble (Boosting)", GradientBoostingClassifier(n_estimators=120, learning_rate=0.08, max_depth=4, subsample=0.8, random_state=RANDOM_STATE), "sample_weight"),
        ("XGBoost", "Ensemble (Boosting)", XGBClassifier(n_estimators=220, learning_rate=0.06, max_depth=5, subsample=0.8, colsample_bytree=0.8, eval_metric="mlogloss", n_jobs=-1, random_state=RANDOM_STATE, verbosity=0), "sample_weight"),
        ("LightGBM", "Ensemble (Boosting)", LGBMClassifier(n_estimators=220, learning_rate=0.06, num_leaves=31, subsample_for_bin=20000, class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE, verbose=-1), "class_weight"),
        ("CatBoost", "Ensemble (Boosting)", CatBoostClassifier(iterations=260, learning_rate=0.07, depth=6, auto_class_weights="Balanced", random_seed=RANDOM_STATE, verbose=0), "class_weight"),
        ("Support Vector Machine", "Kernel", SVC(C=1.0, kernel="rbf", class_weight="balanced", probability=True, random_state=RANDOM_STATE), "subsample_8k"),
        ("K-Nearest Neighbors", "Instance-Based", KNeighborsClassifier(n_neighbors=25, weights="distance", n_jobs=-1), "smote"),
    ]

    # Stratified 3-fold CV for fast, honest variance estimates on the training split
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    results: list[dict[str, Any]] = []
    fitted_models: dict[str, Any] = {}

    for name, family, clf, fit_mode in model_defs:
        t0 = time.time()
        print(f"Training [{name}] ({family}) ...")

        # Cross-validation macro F1 estimate (quick stratified CV)
        cv_scores = []
        cv_idx_source = X_train
        cv_y_source = y_train
        if fit_mode == "subsample_8k":
            sub_X, _, sub_y, _ = train_test_split(X_train, y_train, train_size=min(6000, len(y_train) - 1), stratify=y_train, random_state=RANDOM_STATE)
            cv_idx_source, cv_y_source = sub_X, sub_y

        for tr_idx, va_idx in skf.split(cv_idx_source, cv_y_source):
            from sklearn.base import clone  # noqa: PLC0415

            c_fold = clone(clf)
            if fit_mode == "sample_weight":
                w_fold = np.array([class_weight_dict[int(yi)] for yi in cv_y_source[tr_idx]])
                c_fold.fit(cv_idx_source[tr_idx], cv_y_source[tr_idx], sample_weight=w_fold)
            elif fit_mode == "smote":
                # Avoid leaking val fold into SMOTE
                sm_f = SMOTE(random_state=RANDOM_STATE)
                x_tr_s, _, y_tr_s, _ = train_test_split(cv_idx_source[tr_idx], cv_y_source[tr_idx], train_size=min(5000, len(tr_idx) - 1), stratify=cv_y_source[tr_idx], random_state=RANDOM_STATE)
                x_rs, y_rs = sm_f.fit_resample(x_tr_s, y_tr_s)
                c_fold.fit(x_rs, y_rs)
            else:
                c_fold.fit(cv_idx_source[tr_idx], cv_y_source[tr_idx])
            preds_va = np.asarray(c_fold.predict(cv_idx_source[va_idx])).ravel()
            cv_scores.append(float(f1_score(cv_y_source[va_idx], preds_va, average="macro", zero_division=0)))

        # Final fit on full training split
        if fit_mode == "sample_weight":
            clf.fit(X_train, y_train, sample_weight=sample_weights_train)
        elif fit_mode == "smote":
            clf.fit(X_train_smote, y_train_smote)
        elif fit_mode == "subsample_8k":
            s_X, _, s_y, _ = train_test_split(X_train, y_train, train_size=min(8000, len(y_train) - 1), stratify=y_train, random_state=RANDOM_STATE)
            clf.fit(s_X, s_y)
        else:
            clf.fit(X_train, y_train)

        y_pred = np.asarray(clf.predict(X_test)).ravel()
        y_proba = clf.predict_proba(X_test)
        metrics = compute_metrics(y_test, y_pred, y_proba)
        elapsed = round(time.time() - t0, 2)

        row = {
            "model_name": name,
            "model_family": family,
            "imbalance_strategy": fit_mode,
            "cv_macro_f1_mean": round(float(np.mean(cv_scores)), 4),
            "cv_macro_f1_std": round(float(np.std(cv_scores)), 4),
            "train_time_sec": elapsed,
            **metrics,
            "selection_score": round(_selection_score(metrics), 4),
        }
        results.append(row)
        fitted_models[name] = clf
        print(
            f"  -> {name}: CV Macro-F1={row['cv_macro_f1_mean']:.4f} | Test Macro-F1={row['macro_f1']:.4f} "
            f"| Severe AUC={row['severe_or_fatal_roc_auc']:.4f} | Severe Recall={row['severe_recall']:.4f} ({elapsed}s)"
        )

    # Hyperparameter optimization on the top classical tree/boosting candidate
    results_sorted = sorted(results, key=lambda r: r["selection_score"], reverse=True)
    top_name = results_sorted[0]["model_name"]
    print(f"Running hyperparameter optimization (RandomizedSearchCV) on top candidate: {top_name} ...")
    tuned_info: dict[str, Any] = {"base_model": top_name, "improved": False}

    if top_name in {"LightGBM", "XGBoost", "Random Forest"}:
        from sklearn.base import clone  # noqa: PLC0415

        if top_name == "LightGBM":
            param_dist = {
                "n_estimators": [180, 260, 340],
                "learning_rate": [0.03, 0.05, 0.08],
                "num_leaves": [23, 31, 47],
                "min_child_samples": [15, 25, 40],
                "colsample_bytree": [0.7, 0.85, 1.0],
            }
            base_est = LGBMClassifier(class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE, verbose=-1)
            fit_kw = {}
        elif top_name == "XGBoost":
            param_dist = {
                "n_estimators": [180, 260, 320],
                "learning_rate": [0.03, 0.05, 0.08],
                "max_depth": [4, 5, 6],
                "subsample": [0.75, 0.85, 0.95],
                "colsample_bytree": [0.7, 0.85, 1.0],
            }
            base_est = XGBClassifier(eval_metric="mlogloss", n_jobs=-1, random_state=RANDOM_STATE, verbosity=0)
            fit_kw = {"sample_weight": sample_weights_train}
        else:
            param_dist = {
                "n_estimators": [200, 300],
                "max_depth": [12, 16, 22],
                "min_samples_leaf": [4, 8, 14],
                "max_features": ["sqrt", 0.3],
            }
            base_est = RandomForestClassifier(class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE)
            fit_kw = {}

        search = RandomizedSearchCV(
            base_est,
            param_distributions=param_dist,
            n_iter=6,
            scoring="f1_macro",
            cv=3,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        search.fit(X_train, y_train, **fit_kw)
        tuned_model = search.best_estimator_
        y_pred_t = tuned_model.predict(X_test)
        y_proba_t = tuned_model.predict_proba(X_test)
        tuned_metrics = compute_metrics(y_test, y_pred_t, y_proba_t)
        tuned_score = _selection_score(tuned_metrics)
        tuned_info = {
            "base_model": top_name,
            "best_params": search.best_params_,
            "tuned_cv_macro_f1": round(float(search.best_score_), 4),
            "tuned_test_macro_f1": tuned_metrics["macro_f1"],
            "tuned_selection_score": round(tuned_score, 4),
            "improved": bool(tuned_score > results_sorted[0]["selection_score"]),
        }
        if tuned_info["improved"]:
            print(f"  -> Tuned {top_name} IMPROVED score: {results_sorted[0]['selection_score']:.4f} -> {tuned_score:.4f}")
            fitted_models[top_name] = tuned_model
            for r in results:
                if r["model_name"] == top_name:
                    r.update(tuned_metrics)
                    r["cv_macro_f1_mean"] = round(float(search.best_score_), 4)
                    r["selection_score"] = round(tuned_score, 4)
                    r["tuned"] = True
            results_sorted = sorted(results, key=lambda r: r["selection_score"], reverse=True)

    champion_name = results_sorted[0]["model_name"]
    champion_model = fitted_models[champion_name]
    print(f"CHAMPION CLASSICAL MODEL: {champion_name} (score={results_sorted[0]['selection_score']:.4f})")

    # Persist artifacts
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    joblib.dump(champion_model, CHAMPION_MODEL_PATH)

    # Save compact real background sample for SHAP explanations
    bg_size = min(200, len(X_train))
    bg_idx = np.random.RandomState(RANDOM_STATE).choice(len(X_train), size=bg_size, replace=False)
    joblib.dump(
        {
            "X_background": X_train[bg_idx],
            "X_test_sample": X_test[:500],
            "y_test_sample": y_test[:500],
            "feature_names": feature_names,
        },
        BACKGROUND_SAMPLE_PATH,
    )

    # Save categorical option lists & numeric defaults for frontend form validation
    categorical_options = {
        col: sorted(df[col].dropna().astype(str).unique().tolist())
        for col in CATEGORICAL_FEATURES
    }
    numeric_defaults = {
        col: round(float(df[col].median()), 4) for col in NUMERIC_FEATURES
    }
    numeric_ranges = {
        col: {"min": round(float(df[col].min()), 4), "max": round(float(df[col].max()), 4)}
        for col in NUMERIC_FEATURES
    }

    metadata = {
        "champion_model": champion_name,
        "champion_family": results_sorted[0]["model_family"],
        "severity_classes": SEVERITY_ORDER,
        "full_dataset_rows": full_rows,
        "modeling_sample_rows": int(len(df_model)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "transformed_feature_count": int(X_train.shape[1]),
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "excluded_leakage_columns": EXCLUDED_LEAKAGE_COLUMNS,
        "categorical_options": categorical_options,
        "numeric_defaults": numeric_defaults,
        "numeric_ranges": numeric_ranges,
        "class_weights_train": {SEVERITY_ORDER[k]: round(v, 3) for k, v in class_weight_dict.items()},
        "smote_train_rows": int(len(y_train_smote)),
        "hyperparameter_tuning": tuned_info,
        "feature_names": feature_names,
    }
    MODEL_METADATA_JSON.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    comparison_payload = {
        "champion_model": champion_name,
        "selection_criterion": "0.45 * Macro F1 + 0.30 * Severe ROC-AUC + 0.15 * Severe Recall + 0.10 * Weighted F1",
        "full_dataset_rows": full_rows,
        "modeling_sample_rows": int(len(df_model)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "hyperparameter_tuning": tuned_info,
        "models": results_sorted,
    }
    MODEL_COMPARISON_JSON.write_text(json.dumps(comparison_payload, indent=2), encoding="utf-8")

    # Generate Matplotlib model benchmark chart
    _plot_model_comparison(results_sorted, champion_name)

    return comparison_payload


def _plot_model_comparison(results: list[dict[str, Any]], champion_name: str) -> None:
    names = [r["model_name"] for r in results][::-1]
    macro_f1 = [r["macro_f1"] for r in results][::-1]
    severe_auc = [r["severe_or_fatal_roc_auc"] for r in results][::-1]
    colors = ["#ef4444" if n == champion_name else "#3b82f6" for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    axes[0].barh(names, macro_f1, color=colors)
    axes[0].set_title("Test Macro F1-Score by Model", fontweight="bold")
    axes[0].set_xlabel("Macro F1")

    axes[1].barh(names, severe_auc, color="#10b981")
    axes[1].set_title("Severe (Serious + Fatal) ROC-AUC by Model", fontweight="bold")
    axes[1].set_xlabel("ROC-AUC")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison_benchmark.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    train_all_classical_models()

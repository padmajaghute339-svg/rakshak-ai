"""Unit tests for the RAKSHAK AI ML, DL, XAI, and Geospatial artifacts."""
from __future__ import annotations

import json
import joblib
import pandas as pd

from ml.config import (
    ALL_MODEL_FEATURES,
    ANN_HISTORY_JSON,
    ANN_MODEL_PATH,
    CHAMPION_MODEL_PATH,
    CLEAN_DATA_CSV,
    EXCLUDED_LEAKAGE_COLUMNS,
    FEATURE_IMPORTANCE_JSON,
    FOLIUM_MAP_HTML,
    HOTSPOTS_GEOJSON,
    MODEL_COMPARISON_JSON,
    MODEL_METADATA_JSON,
    PREPROCESSOR_PATH,
    QUALITY_REPORT_JSON,
)


def test_cleaned_dataset_exists_and_clean():
    assert CLEAN_DATA_CSV.exists(), "Cleaned dataset CSV missing"
    df = pd.read_csv(CLEAN_DATA_CSV)
    assert len(df) > 50000
    assert df["accident_severity"].isin(["Slight", "Serious", "Fatal"]).all()
    assert df["latitude"].between(49.5, 61.5).all()
    assert df["longitude"].between(-8.5, 2.5).all()
    assert df.isna().sum().sum() == 0


def test_no_post_outcome_leakage_in_model_features():
    for col in EXCLUDED_LEAKAGE_COLUMNS:
        assert col not in ALL_MODEL_FEATURES, f"Leakage column {col} found in ALL_MODEL_FEATURES!"


def test_all_required_models_evaluated():
    assert MODEL_COMPARISON_JSON.exists()
    data = json.loads(MODEL_COMPARISON_JSON.read_text(encoding="utf-8"))
    model_names = {m["model_name"] for m in data["models"]}
    expected = {
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "Gradient Boosting",
        "XGBoost",
        "LightGBM",
        "CatBoost",
        "Support Vector Machine",
        "K-Nearest Neighbors",
        "Tabular ANN (Keras)",
    }
    assert expected.issubset(model_names), f"Missing models: {expected - model_names}"


def test_serialized_artifacts_and_shap():
    assert PREPROCESSOR_PATH.exists()
    assert CHAMPION_MODEL_PATH.exists()
    assert MODEL_METADATA_JSON.exists()
    assert FEATURE_IMPORTANCE_JSON.exists()
    assert ANN_MODEL_PATH.exists()
    assert ANN_HISTORY_JSON.exists()
    assert QUALITY_REPORT_JSON.exists()

    pre = joblib.load(PREPROCESSOR_PATH)
    model = joblib.load(CHAMPION_MODEL_PATH)
    assert hasattr(pre, "transform")
    assert hasattr(model, "predict_proba")

    fi = json.loads(FEATURE_IMPORTANCE_JSON.read_text(encoding="utf-8"))
    assert len(fi["grouped_features"]) >= 5
    assert "causation" in fi["causation_disclaimer"].lower()


def test_geospatial_artifacts():
    assert HOTSPOTS_GEOJSON.exists()
    assert FOLIUM_MAP_HTML.exists()
    geo = json.loads(HOTSPOTS_GEOJSON.read_text(encoding="utf-8"))
    assert geo["type"] == "FeatureCollection"
    assert geo["metadata"]["total_clusters_found"] > 0

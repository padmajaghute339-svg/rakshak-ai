"""Master orchestrator for the RAKSHAK AI ML, DL, XAI, and Geospatial pipeline."""
from __future__ import annotations

import time

from ml.data_pipeline import load_and_clean_data
from ml.explainability import compute_global_shap_importance
from ml.geo_analytics import build_geospatial_artifacts
from ml.train_ann import train_keras_ann
from ml.train_models import train_all_classical_models


def run_full_pipeline() -> None:
    t_start = time.time()
    print("=== [1/5] Data Cleaning, Engineering, EDA & Quality Report ===")
    clean_df, _ = load_and_clean_data()

    print("\n=== [2/5] Geospatial Hotspot Detection (GeoPandas + DBSCAN + Folium) ===")
    build_geospatial_artifacts(clean_df)

    print("\n=== [3/5] Classical ML Benchmark (9 Models + SMOTE + CV + Tuning) ===")
    train_all_classical_models(sample_size=30000)

    print("\n=== [4/5] Deep Learning Tabular ANN (TensorFlow / Keras) ===")
    train_keras_ann(sample_size=30000, epochs=35)

    print("\n=== [5/5] Global SHAP Explainability ===")
    compute_global_shap_importance(max_samples=250)

    print(f"\nALL PIPELINE STAGES COMPLETED in {time.time() - t_start:.1f}s.")


if __name__ == "__main__":
    run_full_pipeline()

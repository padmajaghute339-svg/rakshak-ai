"""Model benchmark, feature importance, ANN history, and dataset metadata service."""
from __future__ import annotations

import json
from typing import Any

from ml.config import (
    ANN_HISTORY_JSON,
    FEATURE_IMPORTANCE_JSON,
    MODEL_COMPARISON_JSON,
    MODEL_METADATA_JSON,
    QUALITY_REPORT_JSON,
)


def _read_json(path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


class ModelInfoService:
    def get_model_performance(self) -> dict[str, Any]:
        comp = _read_json(MODEL_COMPARISON_JSON)
        ann_hist = _read_json(ANN_HISTORY_JSON)
        meta = _read_json(MODEL_METADATA_JSON)
        return {
            **comp,
            "ann_training": ann_hist,
            "class_weights_train": meta.get("class_weights_train", {}),
            "smote_train_rows": meta.get("smote_train_rows", 0),
            "transformed_feature_count": meta.get("transformed_feature_count", 0),
        }

    def get_feature_importance(self) -> dict[str, Any]:
        return _read_json(FEATURE_IMPORTANCE_JSON)

    def get_dataset_info(self) -> dict[str, Any]:
        quality = _read_json(QUALITY_REPORT_JSON)
        meta = _read_json(MODEL_METADATA_JSON)
        return {
            **quality,
            "feature_schema": {
                "categorical_features": meta.get("categorical_features", []),
                "numeric_features": meta.get("numeric_features", []),
                "categorical_options": meta.get("categorical_options", {}),
                "numeric_defaults": meta.get("numeric_defaults", {}),
                "numeric_ranges": meta.get("numeric_ranges", {}),
            },
            "champion_model": meta.get("champion_model"),
        }


model_info_service = ModelInfoService()

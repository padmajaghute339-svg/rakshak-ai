"""Real ML / Deep Learning model serving and SHAP local explanation service."""
from __future__ import annotations

import json
import math
import os
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sqlalchemy.orm import Session

from backend.db_models import AppLog, PredictionLog
from backend.schemas import PredictionRequest
from ml.config import (
    ALL_MODEL_FEATURES,
    ANN_MODEL_PATH,
    BACKGROUND_SAMPLE_PATH,
    CHAMPION_MODEL_PATH,
    MODEL_METADATA_JSON,
    PREPROCESSOR_PATH,
    SEVERITY_ORDER,
)
from ml.explainability import explain_single_row

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def _month_to_season(month: int) -> str:
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Spring"
    if month in (6, 7, 8):
        return "Summer"
    return "Autumn"


class PredictionService:
    def __init__(self) -> None:
        self.preprocessor: Any = None
        self.champion_model: Any = None
        self.ann_model: Any = None
        self.explainer: Any = None
        self.feature_names: list[str] = []
        self.metadata: dict[str, Any] = {}
        self.load_artifacts()

    def load_artifacts(self) -> None:
        if PREPROCESSOR_PATH.exists():
            self.preprocessor = joblib.load(PREPROCESSOR_PATH)
        if CHAMPION_MODEL_PATH.exists():
            self.champion_model = joblib.load(CHAMPION_MODEL_PATH)
        if MODEL_METADATA_JSON.exists():
            self.metadata = json.loads(MODEL_METADATA_JSON.read_text(encoding="utf-8"))
        if BACKGROUND_SAMPLE_PATH.exists():
            bg = joblib.load(BACKGROUND_SAMPLE_PATH)
            self.feature_names = bg.get("feature_names", [])
            if self.champion_model is not None:
                try:
                    self.explainer = shap.TreeExplainer(self.champion_model)
                except Exception:
                    try:
                        self.explainer = shap.KernelExplainer(
                            self.champion_model.predict_proba, bg["X_background"][:35]
                        )
                    except Exception:
                        self.explainer = None

    def _ensure_ann_loaded(self) -> bool:
        if self.ann_model is not None:
            return True
        if not ANN_MODEL_PATH.exists():
            return False
        try:
            from tensorflow import keras  # noqa: PLC0415

            self.ann_model = keras.models.load_model(ANN_MODEL_PATH)
            return True
        except Exception:
            self.ann_model = None
            return False

    @property
    def model_loaded(self) -> bool:
        return self.preprocessor is not None and self.champion_model is not None

    @property
    def ann_loaded(self) -> bool:
        return self.preprocessor is not None and (self.ann_model is not None or ANN_MODEL_PATH.exists())

    def _build_feature_row(self, req: PredictionRequest) -> pd.DataFrame:
        season = _month_to_season(req.month)
        is_weekend = 1 if req.day_of_week in {"Saturday", "Sunday"} else 0
        is_night = 1 if req.light_condition.startswith("Darkness") else 0
        is_rush_hour = 1 if req.hour_of_day in {7, 8, 9, 16, 17, 18} else 0
        is_adverse_weather = 1 if req.weather_condition in {
            "Raining (No High Winds)",
            "Snowing (No High Winds)",
            "Fine + High Winds",
            "Raining + High Winds",
            "Snowing + High Winds",
            "Fog or Mist",
        } else 0
        is_slippery_surface = 1 if req.road_surface in {
            "Wet or Damp", "Snow", "Frost or Ice", "Flood (>3cm)", "Oil or Diesel", "Mud",
        } else 0
        is_vulnerable_vehicle = 1 if req.vehicle_category in {"Motorcycle", "Pedal Cycle"} else 0
        high_speed_flag = 1 if req.speed_limit_mph >= 60 else 0

        row = {
            "region": req.region,
            "day_of_week": req.day_of_week,
            "road_class": req.road_class,
            "road_type": req.road_type,
            "junction_detail": req.junction_detail,
            "junction_control": req.junction_control,
            "light_condition": req.light_condition,
            "weather_condition": req.weather_condition,
            "road_surface": req.road_surface,
            "urban_or_rural": req.urban_or_rural,
            "vehicle_category": req.vehicle_category,
            "vehicle_manoeuvre": req.vehicle_manoeuvre,
            "driver_age_band": req.driver_age_band,
            "driver_sex": req.driver_sex,
            "season": season,
            "latitude": req.latitude,
            "longitude": req.longitude,
            "speed_limit_mph": req.speed_limit_mph,
            "number_of_vehicles": req.number_of_vehicles,
            "hour_of_day": req.hour_of_day,
            "month": req.month,
            "vehicle_age_years": req.vehicle_age_years,
            "is_weekend": is_weekend,
            "is_night": is_night,
            "is_rush_hour": is_rush_hour,
            "is_adverse_weather": is_adverse_weather,
            "is_slippery_surface": is_slippery_surface,
            "is_vulnerable_vehicle": is_vulnerable_vehicle,
            "high_speed_flag": high_speed_flag,
            "hour_sin": math.sin(2 * math.pi * req.hour_of_day / 24.0),
            "hour_cos": math.cos(2 * math.pi * req.hour_of_day / 24.0),
            "month_sin": math.sin(2 * math.pi * req.month / 12.0),
            "month_cos": math.cos(2 * math.pi * req.month / 12.0),
        }
        return pd.DataFrame([row])[ALL_MODEL_FEATURES]

    def predict(
        self,
        req: PredictionRequest,
        db: Session,
        user_id: int | None = None,
    ) -> dict[str, Any]:
        if not self.model_loaded:
            raise RuntimeError("Trained model artifacts are not loaded. Run the ML pipeline first.")

        X_raw = self._build_feature_row(req)
        X_transformed = self.preprocessor.transform(X_raw)

        use_ann = req.model_choice.lower() == "ann" and self._ensure_ann_loaded()
        if use_ann:
            proba = self.ann_model.predict(X_transformed.astype(np.float32), verbose=0)[0]
            model_used = "Tabular ANN (Keras)"
        else:
            proba = self.champion_model.predict_proba(X_transformed)[0]
            model_used = str(self.metadata.get("champion_model", "Champion ML Model"))

        proba = np.asarray(proba, dtype=float)
        proba = np.clip(proba, 0.0, 1.0)
        proba = proba / (proba.sum() or 1.0)

        pred_idx = int(np.argmax(proba))
        predicted_severity = SEVERITY_ORDER[pred_idx]
        confidence = float(proba[pred_idx])

        severe_prob = float(proba[1] + proba[2])
        if predicted_severity == "Fatal" or proba[2] >= 0.25:
            risk_level = "Critical"
        elif predicted_severity == "Serious" or severe_prob >= 0.45:
            risk_level = "Elevated"
        else:
            risk_level = "Moderate-Low"

        # SHAP explanation (always computed from champion tree explainer for fast, exact local attribution)
        contributors: list[dict[str, Any]] = []
        if self.explainer is not None and self.feature_names:
            contributors = explain_single_row(
                self.champion_model,
                self.explainer,
                X_transformed,
                self.feature_names,
                pred_idx,
                top_k=10,
            )

        pos = [c["label"] for c in contributors if c["direction"] == "increases_risk"][:3]
        neg = [c["label"] for c in contributors if c["direction"] == "decreases_risk"][:2]
        if pos:
            explanation = (
                f"The {model_used} model classified this scenario as {predicted_severity} "
                f"({confidence * 100:.1f}% probability). Key upward model contributors: "
                f"{', '.join(pos)}."
            )
            if neg:
                explanation += f" Moderating factors lowering this class score: {', '.join(neg)}."
        else:
            explanation = (
                f"The {model_used} model classified this scenario as {predicted_severity} "
                f"with {confidence * 100:.1f}% estimated probability based on historical STATS19 patterns."
            )

        if use_ann:
            explanation += " Local SHAP feature attributions are shown from the champion tree model as a structural reference."

        probabilities = {
            SEVERITY_ORDER[i]: round(float(proba[i]), 4) for i in range(len(SEVERITY_ORDER))
        }

        # Persist prediction record to SQLAlchemy DB (PostgreSQL / SQLite fallback)
        log_entry = PredictionLog(
            user_id=user_id,
            model_used=model_used,
            predicted_severity=predicted_severity,
            prob_slight=probabilities["Slight"],
            prob_serious=probabilities["Serious"],
            prob_fatal=probabilities["Fatal"],
            confidence=round(confidence, 4),
            region=req.region,
            speed_limit_mph=req.speed_limit_mph,
            input_payload=req.model_dump(),
            top_contributors=contributors,
        )
        db.add(log_entry)
        db.add(AppLog(level="INFO", event="prediction_served", detail=f"{model_used} -> {predicted_severity} ({confidence:.3f})"))
        db.commit()
        db.refresh(log_entry)

        return {
            "prediction_id": int(log_entry.id),
            "predicted_severity": predicted_severity,
            "confidence": round(confidence, 4),
            "probabilities": probabilities,
            "risk_level": risk_level,
            "model_used": model_used,
            "top_contributors": contributors,
            "explanation_summary": explanation,
            "causation_note": (
                "Important: Feature contributions reflect statistical associations learned from "
                "UK DfT STATS19 2023 records. They indicate model correlation and influence, NOT direct causation."
            ),
        }


prediction_service = PredictionService()

"""Integration tests for RAKSHAK AI FastAPI REST endpoints."""
from __future__ import annotations

import uuid
from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_health_endpoint():
    with TestClient(app) as c:
        res = c.get("/api/health")
        assert res.status_code == 200
        body = res.json()
        assert body["database_connected"] is True
        assert body["model_loaded"] is True
        assert body["dataset_rows"] > 50000


def test_analytics_and_filtering():
    with TestClient(app) as c:
        all_res = c.get("/api/analytics")
        assert all_res.status_code == 200
        all_count = all_res.json()["kpis"]["total_accidents"]
        assert all_count > 50000

        filt_res = c.get("/api/analytics", params={"region": "Greater London", "severity": "Serious"})
        assert filt_res.status_code == 200
        filt_count = filt_res.json()["kpis"]["total_accidents"]
        assert 0 < filt_count < all_count


def test_model_performance_and_feature_importance():
    with TestClient(app) as c:
        m = c.get("/api/model-performance")
        assert m.status_code == 200
        assert len(m.json()["models"]) >= 10

        fi = c.get("/api/feature-importance")
        assert fi.status_code == 200
        assert len(fi.json()["top_encoded_features"]) >= 10


def test_accident_map_and_dataset_info():
    with TestClient(app) as c:
        geo = c.get("/api/accident-map", params={"region": "North West", "max_points": 300})
        assert geo.status_code == 200
        body = geo.json()
        assert body["points_returned"] <= 300
        assert body["total_matching"] > 0

        f_html = c.get("/api/accident-map/folium")
        assert f_html.status_code == 200
        assert "leaflet" in f_html.text.lower() or "html" in f_html.text.lower()

        ds = c.get("/api/dataset-info")
        assert ds.status_code == 200
        assert ds.json()["post_cleaning_missing"] == 0


def test_predict_real_model_and_shap():
    payload = {
        "region": "South East",
        "latitude": 51.28,
        "longitude": 0.52,
        "day_of_week": "Friday",
        "month": 11,
        "hour_of_day": 22,
        "road_class": "A Road",
        "road_type": "Single Carriageway",
        "speed_limit_mph": 60,
        "junction_detail": "Not at Junction",
        "junction_control": "Not at Junction",
        "light_condition": "Darkness - No Lighting",
        "weather_condition": "Raining (No High Winds)",
        "road_surface": "Wet or Damp",
        "urban_or_rural": "Rural",
        "vehicle_category": "Motorcycle",
        "vehicle_manoeuvre": "Going Ahead Other",
        "vehicle_age_years": 6.0,
        "driver_age_band": "26-35",
        "driver_sex": "Male",
        "number_of_vehicles": 1,
        "model_choice": "champion",
    }
    with TestClient(app) as c:
        res = c.post("/api/predict", json=payload)
        assert res.status_code == 200
        body = res.json()
        assert body["predicted_severity"] in {"Slight", "Serious", "Fatal"}
        probs = body["probabilities"]
        assert abs(sum(probs.values()) - 1.0) < 0.02
        assert isinstance(body["top_contributors"], list)
        assert body["prediction_id"] is not None

        # Verify prediction logged to database history
        hist = c.get("/api/predictions/history")
        assert hist.status_code == 200
        assert any(item["id"] == body["prediction_id"] for item in hist.json()["items"])


def test_predict_validation_rejects_bad_coords():
    bad_payload = {
        "region": "Greater London",
        "latitude": 12.0,  # Outside UK bounds
        "longitude": -0.12,
        "day_of_week": "Monday",
        "month": 5,
        "hour_of_day": 10,
        "road_class": "A Road",
        "road_type": "Single Carriageway",
        "speed_limit_mph": 30,
        "junction_detail": "Not at Junction",
        "junction_control": "Not at Junction",
        "light_condition": "Daylight",
        "weather_condition": "Fine (No High Winds)",
        "road_surface": "Dry",
        "urban_or_rural": "Urban",
        "vehicle_category": "Car",
        "vehicle_manoeuvre": "Going Ahead Other",
        "vehicle_age_years": 5.0,
        "driver_age_band": "26-35",
        "driver_sex": "Female",
        "number_of_vehicles": 2,
        "model_choice": "champion",
    }
    with TestClient(app) as c:
        res = c.post("/api/predict", json=bad_payload)
        assert res.status_code == 422


def test_auth_and_report_generation():
    unique_email = f"analyst_{uuid.uuid4().hex[:8]}@rakshak.ai"
    with TestClient(app) as c:
        reg = c.post("/api/auth/register", json={
            "email": unique_email,
            "full_name": "Test Analyst",
            "password": "StrongPassword123",
        })
        assert reg.status_code == 200
        token = reg.json()["access_token"]

        me = c.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert me.status_code == 200
        assert me.json()["email"] == unique_email

        rep = c.post(
            "/api/reports/generate",
            json={"title": "Test Audit PDF", "region": "Greater London"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert rep.status_code == 200
        rep_id = rep.json()["id"]
        dl = c.get(f"/api/reports/{rep_id}/download")
        assert dl.status_code == 200
        assert dl.headers["content-type"] == "application/pdf"

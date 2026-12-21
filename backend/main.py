"""RAKSHAK AI FastAPI application exposing ML prediction, analytics, geo, XAI, reports & auth APIs."""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from sqlalchemy.orm import Session

from backend.config import settings
from backend.database import Base, SessionLocal, check_db_health, engine, get_db
from backend.db_models import AppLog, DatasetMetadata, PredictionLog, ReportMetadata, User
from backend.schemas import (
    AuthResponse,
    GenerateReportRequest,
    HealthResponse,
    LoginRequest,
    PredictionRequest,
    PredictionResponse,
    RegisterRequest,
    UserResponse,
)
from backend.services.analytics_service import analytics_service
from backend.services.auth_service import (
    create_access_token,
    get_optional_user,
    hash_password,
    require_user,
    verify_password,
)
from backend.services.geo_service import geo_service
from backend.services.model_service import model_info_service
from backend.services.prediction_service import prediction_service
from backend.services.report_service import generate_safety_report_pdf, get_report_path
from ml.config import FIGURES_DIR


def _seed_dataset_metadata() -> None:
    """Record dataset provenance metadata once without duplicating the raw dataset."""
    info = model_info_service.get_dataset_info()
    if not info or not info.get("cleaned_rows"):
        return
    with SessionLocal() as db:
        existing = db.query(DatasetMetadata).first()
        if existing is None:
            db.add(DatasetMetadata(
                name=info.get("dataset_name", "UK DfT STATS19 2023"),
                source_url=info.get("source_url"),
                license=info.get("license"),
                row_count=int(info.get("cleaned_rows", 0)),
                column_count=int(info.get("cleaned_columns", 0)),
                date_start=(info.get("date_range") or {}).get("start"),
                date_end=(info.get("date_range") or {}).get("end"),
                notes="Metadata only — raw collision data is served from disk, never duplicated into PostgreSQL.",
            ))
            db.add(AppLog(level="INFO", event="startup", detail="RAKSHAK AI API initialized with STATS19 2023 metadata."))
            db.commit()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    Base.metadata.create_all(bind=engine)
    _seed_dataset_metadata()
    yield


app = FastAPI(
    title="RAKSHAK AI API",
    description="AI-Powered Road Accident Severity Prediction, Explainability & Geospatial Safety Analytics",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    db_ok, db_info = check_db_health()
    return HealthResponse(
        status="ok" if (db_ok and prediction_service.model_loaded) else "degraded",
        service="RAKSHAK AI Backend",
        database_connected=db_ok,
        database_dialect=db_info if db_ok else "unavailable",
        model_loaded=prediction_service.model_loaded,
        ann_loaded=prediction_service.ann_loaded,
        dataset_rows=analytics_service.row_count,
        details={
            "champion_model": prediction_service.metadata.get("champion_model"),
            "db_status": "connected" if db_ok else db_info,
            "environment": settings.app_env,
        },
    )


@app.post("/api/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict_severity(
    payload: PredictionRequest,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_optional_user),
) -> PredictionResponse:
    if not prediction_service.model_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Trained ML model is not available. Run the training pipeline first.",
        )
    try:
        result = prediction_service.predict(
            payload,
            db=db,
            user_id=user.id if user else None,
        )
        return PredictionResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Prediction error: {exc}") from exc


@app.get("/api/predictions/history", tags=["Prediction"])
def get_prediction_history(
    limit: int = Query(default=25, ge=1, le=200),
    db: Session = Depends(get_db),
):
    rows = (
        db.query(PredictionLog)
        .order_by(PredictionLog.created_at.desc())
        .limit(limit)
        .all()
    )
    return {
        "count": len(rows),
        "items": [
            {
                "id": r.id,
                "model_used": r.model_used,
                "predicted_severity": r.predicted_severity,
                "prob_slight": r.prob_slight,
                "prob_serious": r.prob_serious,
                "prob_fatal": r.prob_fatal,
                "confidence": r.confidence,
                "region": r.region,
                "speed_limit_mph": r.speed_limit_mph,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ],
    }


@app.get("/api/analytics", tags=["Analytics"])
def get_analytics(
    region: str | None = Query(default=None),
    severity: str | None = Query(default=None),
    weather: str | None = Query(default=None),
    road_type: str | None = Query(default=None),
    light_condition: str | None = Query(default=None),
    urban_or_rural: str | None = Query(default=None),
    day_of_week: str | None = Query(default=None),
    vehicle_category: str | None = Query(default=None),
):
    data = analytics_service.get_analytics(
        region=region,
        severity=severity,
        weather=weather,
        road_type=road_type,
        light_condition=light_condition,
        urban_or_rural=urban_or_rural,
        day_of_week=day_of_week,
        vehicle_category=vehicle_category,
    )
    return data


@app.get("/api/model-performance", tags=["Models"])
def get_model_performance():
    perf = model_info_service.get_model_performance()
    if not perf:
        raise HTTPException(status_code=404, detail="Model performance metrics not found.")
    return perf


@app.get("/api/feature-importance", tags=["Explainability"])
def get_feature_importance():
    fi = model_info_service.get_feature_importance()
    if not fi:
        raise HTTPException(status_code=404, detail="Feature importance artifact not found.")
    return fi


@app.get("/api/accident-map", tags=["Geospatial"])
def get_accident_map(
    region: str | None = Query(default=None),
    severity: str | None = Query(default=None),
    road_type: str | None = Query(default=None),
    urban_or_rural: str | None = Query(default=None),
    max_points: int = Query(default=2500, ge=200, le=6000),
):
    return geo_service.get_map_data(
        region=region,
        severity=severity,
        road_type=road_type,
        urban_or_rural=urban_or_rural,
        max_points=max_points,
    )


@app.get("/api/accident-map/folium", response_class=HTMLResponse, tags=["Geospatial"])
def get_folium_map_html():
    html = geo_service.get_folium_html()
    if html is None:
        raise HTTPException(status_code=404, detail="Folium map HTML not generated yet.")
    return HTMLResponse(content=html)


@app.get("/api/accident-map/osmnx", tags=["Geospatial"])
def get_osmnx_road_network(
    lat: float = Query(..., ge=49.5, le=61.5),
    lon: float = Query(..., ge=-8.5, le=2.5),
):
    return geo_service.get_osmnx_context(lat, lon)


@app.get("/api/dataset-info", tags=["Dataset"])
def get_dataset_info():
    info = model_info_service.get_dataset_info()
    if not info:
        raise HTTPException(status_code=404, detail="Dataset info report not found.")
    return info


@app.get("/api/figures/{filename}", tags=["Reports"])
def get_figure_png(filename: str):
    safe_name = Path(filename).name
    if not safe_name.endswith(".png"):
        raise HTTPException(status_code=400, detail="Only PNG figures are supported.")
    path = (FIGURES_DIR / safe_name).resolve()
    if not path.exists() or path.parent != FIGURES_DIR.resolve():
        raise HTTPException(status_code=404, detail="Figure not found.")
    return FileResponse(str(path), media_type="image/png")


@app.get("/api/reports", tags=["Reports"])
def list_reports(db: Session = Depends(get_db)):
    rows = db.query(ReportMetadata).order_by(ReportMetadata.created_at.desc()).limit(30).all()
    return {
        "items": [
            {
                "id": r.id,
                "title": r.title,
                "file_name": r.file_name,
                "file_size_bytes": r.file_size_bytes,
                "filter_region": r.filter_region,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]
    }


@app.post("/api/reports/generate", tags=["Reports"])
def create_report(
    payload: GenerateReportRequest,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_optional_user),
):
    rec = generate_safety_report_pdf(
        db=db,
        title=payload.title,
        region=payload.region,
        user_id=user.id if user else None,
    )
    return {
        "id": rec.id,
        "title": rec.title,
        "file_name": rec.file_name,
        "file_size_bytes": rec.file_size_bytes,
        "filter_region": rec.filter_region,
        "download_url": f"/api/reports/{rec.id}/download",
        "created_at": rec.created_at.isoformat() if rec.created_at else None,
    }


@app.get("/api/reports/{report_id}/download", tags=["Reports"])
def download_report(report_id: int, db: Session = Depends(get_db)):
    rec = db.query(ReportMetadata).filter(ReportMetadata.id == report_id).first()
    if rec is None:
        raise HTTPException(status_code=404, detail="Report not found.")
    path = get_report_path(rec.file_name)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Report PDF missing on disk.")
    return FileResponse(str(path), media_type="application/pdf", filename=rec.file_name)


@app.post("/api/auth/register", response_model=AuthResponse, tags=["Auth"])
def register(payload: RegisterRequest, db: Session = Depends(get_db)) -> AuthResponse:
    exists = db.query(User).filter(User.email == payload.email.lower()).first()
    if exists is not None:
        raise HTTPException(status_code=400, detail="An account with this email already exists.")
    user = User(
        email=payload.email.lower(),
        full_name=payload.full_name.strip(),
        password_hash=hash_password(payload.password),
        role="analyst",
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    token = create_access_token(user.id, user.email)
    return AuthResponse(access_token=token, user=UserResponse.model_validate(user))


@app.post("/api/auth/login", response_model=AuthResponse, tags=["Auth"])
def login(payload: LoginRequest, db: Session = Depends(get_db)) -> AuthResponse:
    user = db.query(User).filter(User.email == payload.email.lower()).first()
    if user is None or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    token = create_access_token(user.id, user.email)
    return AuthResponse(access_token=token, user=UserResponse.model_validate(user))


@app.get("/api/auth/me", response_model=UserResponse, tags=["Auth"])
def get_me(user: User = Depends(require_user)) -> UserResponse:
    return UserResponse.model_validate(user)

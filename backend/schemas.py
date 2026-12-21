"""Pydantic schemas for RAKSHAK AI REST API requests and responses."""
from __future__ import annotations

from typing import Any
from pydantic import BaseModel, ConfigDict, EmailStr, Field


class PredictionRequest(BaseModel):
    region: str = Field(..., min_length=2, max_length=100)
    latitude: float = Field(..., ge=49.5, le=61.5)
    longitude: float = Field(..., ge=-8.5, le=2.5)
    day_of_week: str = Field(...)
    month: int = Field(..., ge=1, le=12)
    hour_of_day: int = Field(..., ge=0, le=23)
    road_class: str = Field(...)
    road_type: str = Field(...)
    speed_limit_mph: float = Field(..., ge=20, le=70)
    junction_detail: str = Field(...)
    junction_control: str = Field(...)
    light_condition: str = Field(...)
    weather_condition: str = Field(...)
    road_surface: str = Field(...)
    urban_or_rural: str = Field(...)
    vehicle_category: str = Field(...)
    vehicle_manoeuvre: str = Field(...)
    vehicle_age_years: float = Field(default=8.0, ge=0, le=50)
    driver_age_band: str = Field(...)
    driver_sex: str = Field(default="Male")
    number_of_vehicles: int = Field(default=2, ge=1, le=20)
    model_choice: str = Field(default="champion", description="'champion' or 'ann'")


class FeatureContribution(BaseModel):
    feature: str
    label: str
    contribution: float
    direction: str


class PredictionResponse(BaseModel):
    prediction_id: int | None
    predicted_severity: str
    confidence: float
    probabilities: dict[str, float]
    risk_level: str
    model_used: str
    top_contributors: list[FeatureContribution]
    explanation_summary: str
    causation_note: str


class RegisterRequest(BaseModel):
    email: EmailStr
    full_name: str = Field(..., min_length=2, max_length=120)
    password: str = Field(..., min_length=6, max_length=128)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1, max_length=128)


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    email: str
    full_name: str
    role: str


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserResponse


class GenerateReportRequest(BaseModel):
    title: str = Field(default="RAKSHAK AI Road Safety Audit Report", min_length=3, max_length=200)
    region: str | None = Field(default=None)


class HealthResponse(BaseModel):
    status: str
    service: str
    database_connected: bool
    database_dialect: str
    model_loaded: bool
    ann_loaded: bool
    dataset_rows: int
    details: dict[str, Any]

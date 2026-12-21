"""Filtered real-dataset analytics service backed by cleaned STATS19 2023 data."""
from __future__ import annotations

import json
from typing import Any

import pandas as pd

from ml.config import CLEAN_DATA_CSV, EDA_SUMMARY_JSON
from ml.data_pipeline import build_eda_summary


class AnalyticsService:
    def __init__(self) -> None:
        self._df: pd.DataFrame | None = None
        self._cached_unfiltered: dict[str, Any] | None = None

    def get_df(self) -> pd.DataFrame:
        if self._df is None and CLEAN_DATA_CSV.exists():
            self._df = pd.read_csv(CLEAN_DATA_CSV)
        if self._df is None:
            return pd.DataFrame()
        return self._df

    @property
    def row_count(self) -> int:
        return int(len(self.get_df()))

    def filter_df(
        self,
        region: str | None = None,
        severity: str | None = None,
        weather: str | None = None,
        road_type: str | None = None,
        light_condition: str | None = None,
        urban_or_rural: str | None = None,
        day_of_week: str | None = None,
        vehicle_category: str | None = None,
    ) -> pd.DataFrame:
        df = self.get_df()
        if df.empty:
            return df
        mask = pd.Series(True, index=df.index)
        if region and region != "All":
            mask &= df["region"] == region
        if severity and severity != "All":
            mask &= df["accident_severity"] == severity
        if weather and weather != "All":
            mask &= df["weather_condition"] == weather
        if road_type and road_type != "All":
            mask &= df["road_type"] == road_type
        if light_condition and light_condition != "All":
            mask &= df["light_condition"] == light_condition
        if urban_or_rural and urban_or_rural != "All":
            mask &= df["urban_or_rural"] == urban_or_rural
        if day_of_week and day_of_week != "All":
            mask &= df["day_of_week"] == day_of_week
        if vehicle_category and vehicle_category != "All":
            mask &= df["vehicle_category"] == vehicle_category
        return df[mask]

    def get_filter_options(self) -> dict[str, list[str]]:
        df = self.get_df()
        if df.empty:
            return {}
        return {
            "regions": sorted(df["region"].dropna().unique().tolist()),
            "severities": ["Slight", "Serious", "Fatal"],
            "weather_conditions": sorted(df["weather_condition"].dropna().unique().tolist()),
            "road_types": sorted(df["road_type"].dropna().unique().tolist()),
            "light_conditions": sorted(df["light_condition"].dropna().unique().tolist()),
            "urban_or_rural": sorted(df["urban_or_rural"].dropna().unique().tolist()),
            "days_of_week": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
            "vehicle_categories": sorted(df["vehicle_category"].dropna().unique().tolist()),
        }

    def get_analytics(
        self,
        region: str | None = None,
        severity: str | None = None,
        weather: str | None = None,
        road_type: str | None = None,
        light_condition: str | None = None,
        urban_or_rural: str | None = None,
        day_of_week: str | None = None,
        vehicle_category: str | None = None,
    ) -> dict[str, Any]:
        no_filters = all(
            not v or v == "All"
            for v in [region, severity, weather, road_type, light_condition, urban_or_rural, day_of_week, vehicle_category]
        )
        if no_filters:
            if self._cached_unfiltered is None and EDA_SUMMARY_JSON.exists():
                self._cached_unfiltered = json.loads(EDA_SUMMARY_JSON.read_text(encoding="utf-8"))
            if self._cached_unfiltered is not None:
                return {
                    **self._cached_unfiltered,
                    "filters_applied": {},
                    "filter_options": self.get_filter_options(),
                }

        filtered = self.filter_df(
            region=region,
            severity=severity,
            weather=weather,
            road_type=road_type,
            light_condition=light_condition,
            urban_or_rural=urban_or_rural,
            day_of_week=day_of_week,
            vehicle_category=vehicle_category,
        )
        if filtered.empty:
            return {
                "kpis": {
                    "total_accidents": 0, "slight_count": 0, "serious_count": 0, "fatal_count": 0,
                    "severe_rate_pct": 0.0, "fatal_rate_pct": 0.0, "total_casualties": 0,
                    "avg_speed_limit_mph": 0.0, "night_share_pct": 0.0, "vulnerable_vehicle_pct": 0.0,
                },
                "severity_breakdown": [], "by_region": [], "by_weather": [], "by_road_type": [],
                "by_road_class": [], "by_road_surface": [], "by_light": [], "by_vehicle": [],
                "by_speed_limit": [], "by_urban_rural": [], "by_driver_age": [],
                "by_day_of_week": [], "by_hour": [], "by_month": [],
                "correlation": {"labels": [], "matrix": []},
                "filters_applied": {
                    "region": region, "severity": severity, "weather": weather,
                    "road_type": road_type, "light_condition": light_condition,
                    "urban_or_rural": urban_or_rural, "day_of_week": day_of_week,
                    "vehicle_category": vehicle_category,
                },
                "filter_options": self.get_filter_options(),
            }

        summary = build_eda_summary(filtered)
        return {
            **summary,
            "filters_applied": {
                "region": region, "severity": severity, "weather": weather,
                "road_type": road_type, "light_condition": light_condition,
                "urban_or_rural": urban_or_rural, "day_of_week": day_of_week,
                "vehicle_category": vehicle_category,
            },
            "filter_options": self.get_filter_options(),
        }


analytics_service = AnalyticsService()

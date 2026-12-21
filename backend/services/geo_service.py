"""Geospatial analytics service serving real STATS19 coordinates, hotspots, and Folium HTML maps."""
from __future__ import annotations

import json
from typing import Any

import pandas as pd

from backend.services.analytics_service import analytics_service
from ml.config import FOLIUM_MAP_HTML, HOTSPOTS_GEOJSON
from ml.geo_analytics import query_osmnx_road_stats


class GeoService:
    def __init__(self) -> None:
        self._hotspots_cache: dict[str, Any] | None = None

    def _get_hotspots(self) -> dict[str, Any]:
        if self._hotspots_cache is None and HOTSPOTS_GEOJSON.exists():
            self._hotspots_cache = json.loads(HOTSPOTS_GEOJSON.read_text(encoding="utf-8"))
        return self._hotspots_cache or {"metadata": {}, "hotspots": [], "features": []}

    def get_map_data(
        self,
        region: str | None = None,
        severity: str | None = None,
        road_type: str | None = None,
        urban_or_rural: str | None = None,
        max_points: int = 2500,
    ) -> dict[str, Any]:
        filtered = analytics_service.filter_df(
            region=region,
            severity=severity,
            road_type=road_type,
            urban_or_rural=urban_or_rural,
        )
        total_matching = int(len(filtered))

        # Stratified-ish prioritized sample so Fatal & Serious stay well-represented
        if total_matching > max_points:
            fatal_df = filtered[filtered["accident_severity"] == "Fatal"]
            serious_df = filtered[filtered["accident_severity"] == "Serious"]
            slight_df = filtered[filtered["accident_severity"] == "Slight"]

            f_take = fatal_df.sample(n=min(len(fatal_df), max_points // 3), random_state=42)
            rem = max_points - len(f_take)
            ser_take = serious_df.sample(n=min(len(serious_df), rem // 2), random_state=42)
            rem2 = max_points - len(f_take) - len(ser_take)
            sli_take = slight_df.sample(n=min(len(slight_df), max(0, rem2)), random_state=42)
            sample_df = pd.concat([f_take, ser_take, sli_take], ignore_index=True)
        else:
            sample_df = filtered

        points = [
            {
                "id": str(r.collision_index),
                "lat": float(r.latitude),
                "lon": float(r.longitude),
                "severity": str(r.accident_severity),
                "region": str(r.region),
                "road_type": str(r.road_type),
                "road_class": str(r.road_class),
                "weather": str(r.weather_condition),
                "light": str(r.light_condition),
                "speed_limit_mph": float(r.speed_limit_mph),
                "date": str(r.date_iso),
            }
            for r in sample_df.itertuples(index=False)
        ]

        hs_data = self._get_hotspots()
        hotspots = hs_data.get("hotspots", [])
        if region and region != "All":
            hotspots = [h for h in hotspots if h.get("region") == region]
        if road_type and road_type != "All":
            hotspots = [h for h in hotspots if h.get("dominant_road_type") == road_type]

        # Region summary from full matching rows
        region_summary = []
        road_summary = []
        if not filtered.empty:
            for reg, grp in filtered.groupby("region"):
                tot = int(len(grp))
                fatal_n = int((grp["accident_severity"] == "Fatal").sum())
                serious_n = int((grp["accident_severity"] == "Serious").sum())
                region_summary.append({
                    "region": str(reg),
                    "total": tot,
                    "serious": serious_n,
                    "fatal": fatal_n,
                    "severe_rate_pct": round((serious_n + fatal_n) / tot * 100, 2),
                    "center_lat": round(float(grp["latitude"].mean()), 4),
                    "center_lon": round(float(grp["longitude"].mean()), 4),
                })
            region_summary.sort(key=lambda x: x["total"], reverse=True)

            for rt, grp in filtered.groupby("road_type"):
                tot = int(len(grp))
                fatal_n = int((grp["accident_severity"] == "Fatal").sum())
                serious_n = int((grp["accident_severity"] == "Serious").sum())
                road_summary.append({
                    "road_type": str(rt),
                    "total": tot,
                    "serious": serious_n,
                    "fatal": fatal_n,
                    "severe_rate_pct": round((serious_n + fatal_n) / tot * 100, 2),
                })
            road_summary.sort(key=lambda x: x["severe_rate_pct"], reverse=True)

        return {
            "total_matching": total_matching,
            "points_returned": len(points),
            "coordinate_source": "Official UK DfT STATS19 2023 (real GPS coordinates)",
            "points": points,
            "hotspots": hotspots[:30],
            "hotspot_metadata": hs_data.get("metadata", {}),
            "region_summary": region_summary,
            "road_summary": road_summary,
            "folium_map_available": FOLIUM_MAP_HTML.exists(),
            "filter_options": analytics_service.get_filter_options(),
        }

    def get_folium_html(self) -> str | None:
        if FOLIUM_MAP_HTML.exists():
            return FOLIUM_MAP_HTML.read_text(encoding="utf-8")
        return None

    def get_osmnx_context(self, lat: float, lon: float) -> dict[str, Any]:
        return query_osmnx_road_stats(lat, lon)


geo_service = GeoService()

"""Geospatial analytics using GeoPandas, Folium, OpenStreetMap, DBSCAN hotspots, and optional OSMnx."""
from __future__ import annotations

import json
import math
from typing import Any

import folium
from folium.plugins import HeatMap
import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point
from sklearn.cluster import DBSCAN

from ml.config import (
    CLEAN_DATA_CSV,
    DATA_PROCESSED_DIR,
    FOLIUM_MAP_HTML,
    HOTSPOTS_GEOJSON,
)

EARTH_RADIUS_KM = 6371.0088


def build_geospatial_artifacts(df: pd.DataFrame | None = None) -> dict[str, Any]:
    """Identify real accident hotspots using GeoPandas + Haversine DBSCAN and generate a Folium OSM map."""
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    if df is None:
        df = pd.read_csv(CLEAN_DATA_CSV)

    # Convert real lat/lon records into a GeoPandas GeoDataFrame (EPSG:4326)
    geometry = [Point(xy) for xy in zip(df["longitude"], df["latitude"])]
    gdf = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")

    # Hotspot detection strictly on Serious & Fatal collisions using Haversine DBSCAN
    severe_gdf = gdf[gdf["accident_severity"].isin(["Serious", "Fatal"])].copy()
    coords_rad = np.radians(severe_gdf[["latitude", "longitude"]].to_numpy())
    eps_km = 0.75
    min_samples = 18

    clustering = DBSCAN(
        eps=eps_km / EARTH_RADIUS_KM,
        min_samples=min_samples,
        algorithm="ball_tree",
        metric="haversine",
    ).fit(coords_rad)
    severe_gdf["cluster_id"] = clustering.labels_

    clustered = severe_gdf[severe_gdf["cluster_id"] >= 0]
    hotspot_features: list[dict[str, Any]] = []
    hotspot_summary: list[dict[str, Any]] = []

    if len(clustered) > 0:
        for cid, grp in clustered.groupby("cluster_id"):
            fatal_n = int((grp["accident_severity"] == "Fatal").sum())
            serious_n = int((grp["accident_severity"] == "Serious").sum())
            total_n = int(len(grp))
            lat_c = float(grp["latitude"].mean())
            lon_c = float(grp["longitude"].mean())
            top_region = str(grp["region"].mode().iloc[0])
            top_road = str(grp["road_type"].mode().iloc[0])
            avg_speed = round(float(grp["speed_limit_mph"].mean()), 1)
            risk_score = round(min(100.0, (fatal_n * 6.0 + serious_n * 1.5)), 1)

            entry = {
                "cluster_id": int(cid),
                "latitude": round(lat_c, 6),
                "longitude": round(lon_c, 6),
                "region": top_region,
                "dominant_road_type": top_road,
                "avg_speed_limit_mph": avg_speed,
                "total_severe": total_n,
                "serious_count": serious_n,
                "fatal_count": fatal_n,
                "risk_score": risk_score,
            }
            hotspot_summary.append(entry)
            hotspot_features.append({
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [round(lon_c, 6), round(lat_c, 6)]},
                "properties": entry,
            })

    hotspot_summary.sort(key=lambda x: (x["fatal_count"], x["total_severe"]), reverse=True)
    top_hotspots = hotspot_summary[:60]

    geojson_payload = {
        "type": "FeatureCollection",
        "metadata": {
            "method": "DBSCAN (Haversine metric)",
            "eps_km": eps_km,
            "min_samples": min_samples,
            "total_severe_points_analyzed": int(len(severe_gdf)),
            "total_clusters_found": len(hotspot_summary),
            "crs": "EPSG:4326",
            "coordinate_source": "Official UK DfT STATS19 2023 (real GPS coordinates)",
        },
        "hotspots": top_hotspots,
        "features": hotspot_features[:60],
    }
    HOTSPOTS_GEOJSON.write_text(json.dumps(geojson_payload, indent=2), encoding="utf-8")

    # Build interactive Folium OpenStreetMap HTML artifact (severity heatmap + top hotspots)
    center_lat = float(df["latitude"].median())
    center_lon = float(df["longitude"].median())
    fmap = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=6,
        tiles="CartoDB dark_matter",
        control_scale=True,
    )
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(fmap)

    # Real weighted heatmap using up to 10,000 stratified severe/fatal & slight points
    heat_df = severe_gdf.sample(n=min(8000, len(severe_gdf)), random_state=42)
    heat_data = [
        [float(r.latitude), float(r.longitude), 1.0 if r.accident_severity == "Fatal" else 0.55]
        for r in heat_df.itertuples(index=False)
    ]
    HeatMap(heat_data, name="Severity Heatmap (Serious & Fatal)", radius=11, blur=14, min_opacity=0.35).add_to(fmap)

    # Top DBSCAN hotspot markers
    fg_hotspots = folium.FeatureGroup(name="Top DBSCAN Hotspots")
    for h in top_hotspots[:40]:
        popup_html = (
            f"<b>Hotspot #{h['cluster_id']}</b> ({h['region']})<br>"
            f"Severe Crashes: <b>{h['total_severe']}</b><br>"
            f"Fatal: {h['fatal_count']} | Serious: {h['serious_count']}<br>"
            f"Road: {h['dominant_road_type']} | Avg Speed: {h['avg_speed_limit_mph']} mph"
        )
        color = "#ef4444" if h["fatal_count"] >= 2 else "#f59e0b"
        folium.CircleMarker(
            location=[h["latitude"], h["longitude"]],
            radius=max(5, min(18, math.sqrt(h["total_severe"]) * 1.6)),
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.7,
            popup=folium.Popup(popup_html, max_width=240),
        ).add_to(fg_hotspots)
    fg_hotspots.add_to(fmap)
    folium.LayerControl().add_to(fmap)
    fmap.save(str(FOLIUM_MAP_HTML))

    print(f"Geospatial artifacts saved: {len(hotspot_summary)} hotspots found, Folium map saved to {FOLIUM_MAP_HTML}")
    return geojson_payload


def query_osmnx_road_stats(lat: float, lon: float, dist_m: int = 500) -> dict[str, Any]:
    """Optional live OSMnx road-network enrichment near a coordinate (graceful offline fallback)."""
    try:
        import osmnx as ox  # noqa: PLC0415

        G = ox.graph_from_point((lat, lon), dist=dist_m, network_type="drive")
        stats_dict = ox.basic_stats(G)
        return {
            "available": True,
            "node_count": int(stats_dict.get("n", 0)),
            "edge_count": int(stats_dict.get("m", 0)),
            "street_density_km_per_sqkm": round(float(stats_dict.get("street_density_km", 0.0)), 2),
        }
    except Exception as exc:
        return {"available": False, "reason": str(exc)[:140]}


if __name__ == "__main__":
    build_geospatial_artifacts()

"""Data cleaning, feature engineering, EDA, data quality report, and chart generation."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from ml.config import (
    CLEAN_DATA_CSV,
    DATA_PROCESSED_DIR,
    DAY_OF_WEEK_MAP,
    DRIVER_AGE_BAND_MAP,
    DRIVER_SEX_MAP,
    EDA_SUMMARY_JSON,
    EXCLUDED_LEAKAGE_COLUMNS,
    FIGURES_DIR,
    FIRST_ROAD_CLASS_MAP,
    JUNCTION_CONTROL_MAP,
    JUNCTION_DETAIL_MAP,
    LIGHT_CONDITION_MAP,
    POLICE_FORCE_REGION,
    QUALITY_REPORT_JSON,
    RAW_COLLISION_CSV,
    RAW_VEHICLE_CSV,
    ROAD_SURFACE_MAP,
    ROAD_TYPE_MAP,
    SEVERITY_MAP,
    SEVERITY_ORDER,
    URBAN_RURAL_MAP,
    VEHICLE_MANOEUVRE_MAP,
    VEHICLE_TYPE_MAP,
    WEATHER_CONDITION_MAP,
)

sns.set_theme(style="whitegrid", context="notebook")
SEVERITY_COLORS = {"Slight": "#10b981", "Serious": "#f59e0b", "Fatal": "#ef4444"}


def _collapse_vehicle_category(vtype_label: str) -> str:
    if vtype_label in {"Motorcycle (<=50cc)", "Motorcycle (<=125cc)", "Motorcycle (125-500cc)", "Motorcycle (>500cc)", "Motorcycle (Unknown cc)", "Electric Motorcycle"}:
        return "Motorcycle"
    if vtype_label in {"Van / Light Goods", "Medium Goods (3.5-7.5t)", "Heavy Goods (>=7.5t)", "Goods Vehicle (Unknown)"}:
        return "Goods Vehicle"
    if vtype_label in {"Bus or Coach", "Minibus"}:
        return "Bus / Minibus"
    if vtype_label in {"Car", "Taxi / Private Hire", "Pedal Cycle"}:
        return vtype_label
    return "Other"


def _month_to_season(month: int) -> str:
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Spring"
    if month in (6, 7, 8):
        return "Summer"
    return "Autumn"


def load_and_clean_data() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load official UK DfT STATS19 2023 collision & vehicle CSVs, clean, join, and engineer features."""
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading collisions from {RAW_COLLISION_CSV} ...")
    col_df = pd.read_csv(RAW_COLLISION_CSV, low_memory=False)
    raw_collision_rows = int(len(col_df))
    raw_collision_cols = int(col_df.shape[1])

    print(f"Loading vehicles from {RAW_VEHICLE_CSV} ...")
    veh_df = pd.read_csv(
        RAW_VEHICLE_CSV,
        usecols=[
            "collision_index",
            "vehicle_reference",
            "vehicle_type",
            "vehicle_manoeuvre",
            "sex_of_driver",
            "age_band_of_driver",
            "age_of_vehicle",
        ],
        low_memory=False,
    )
    raw_vehicle_rows = int(len(veh_df))

    # Missingness before cleaning
    raw_missing_counts = {
        k: int(v) for k, v in col_df.isna().sum().items() if int(v) > 0
    }
    raw_sentinel_counts = {}
    for c in ["speed_limit", "weather_conditions", "road_surface_conditions", "light_conditions", "junction_control", "urban_or_rural_area"]:
        if c in col_df.columns:
            raw_sentinel_counts[c] = int((col_df[c] == -1).sum())

    # Deduplicate collisions on collision_index
    dupes_removed = int(col_df.duplicated(subset=["collision_index"]).sum())
    col_df = col_df.drop_duplicates(subset=["collision_index"]).copy()

    # Keep primary vehicle (lowest vehicle_reference) per collision to avoid leaking post-outcome vehicle counts
    veh_primary = (
        veh_df.sort_values(["collision_index", "vehicle_reference"])
        .drop_duplicates(subset=["collision_index"], keep="first")
        .copy()
    )

    df = col_df.merge(
        veh_primary.drop(columns=["vehicle_reference"]),
        on="collision_index",
        how="left",
    )

    # Filter valid UK coordinates & valid severity codes
    before_geo_filter = len(df)
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df = df[
        df["latitude"].between(49.5, 61.5)
        & df["longitude"].between(-8.5, 2.5)
        & df["collision_severity"].isin([1, 2, 3])
    ].copy()
    invalid_geo_or_target_removed = int(before_geo_filter - len(df))

    # Parse date and time
    parsed_date = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
    df["date_iso"] = parsed_date.dt.strftime("%Y-%m-%d").fillna("2023-01-01")
    df["month"] = parsed_date.dt.month.fillna(6).astype(int)
    df["day_of_month"] = parsed_date.dt.day.fillna(15).astype(int)

    time_str = df["time"].fillna("12:00").astype(str)
    hour_parsed = pd.to_numeric(time_str.str.slice(0, 2), errors="coerce")
    df["hour_of_day"] = hour_parsed.clip(0, 23).fillna(12).astype(int)

    # Speed limit cleaning (missing/-1/0 -> median valid speed limit)
    df["speed_limit_mph"] = pd.to_numeric(df["speed_limit"], errors="coerce")
    df.loc[~df["speed_limit_mph"].isin([20, 30, 40, 50, 60, 70]), "speed_limit_mph"] = np.nan
    speed_median = float(df["speed_limit_mph"].median())
    df["speed_limit_mph"] = df["speed_limit_mph"].fillna(speed_median).astype(float)

    # Vehicle age cleaning
    df["vehicle_age_years"] = pd.to_numeric(df["age_of_vehicle"], errors="coerce")
    df.loc[(df["vehicle_age_years"] < 0) | (df["vehicle_age_years"] > 50), "vehicle_age_years"] = np.nan
    veh_age_median = float(df["vehicle_age_years"].median())
    df["vehicle_age_years"] = df["vehicle_age_years"].fillna(veh_age_median).astype(float)

    # Number of vehicles
    df["number_of_vehicles"] = pd.to_numeric(df["number_of_vehicles"], errors="coerce").clip(1, 20).fillna(1).astype(int)

    # Map STATS19 integer codes to clean readable labels
    df["accident_severity"] = df["collision_severity"].map(SEVERITY_MAP)
    df["region"] = df["police_force"].map(POLICE_FORCE_REGION).fillna("Other UK Region")
    df["day_of_week"] = df["day_of_week"].map(DAY_OF_WEEK_MAP).fillna("Unknown")
    df["road_class"] = df["first_road_class"].map(FIRST_ROAD_CLASS_MAP).fillna("Unclassified")
    df["road_type"] = df["road_type"].map(ROAD_TYPE_MAP).fillna("Unknown")
    df["junction_detail"] = df["junction_detail"].map(JUNCTION_DETAIL_MAP).fillna("Other Junction")
    df["junction_control"] = df["junction_control"].map(JUNCTION_CONTROL_MAP).fillna("Not at Junction")
    df["light_condition"] = df["light_conditions"].map(LIGHT_CONDITION_MAP).fillna("Unknown")
    df["weather_condition"] = df["weather_conditions"].map(WEATHER_CONDITION_MAP).fillna("Unknown")
    df["road_surface"] = df["road_surface_conditions"].map(ROAD_SURFACE_MAP).fillna("Unknown")
    df["urban_or_rural"] = df["urban_or_rural_area"].map(URBAN_RURAL_MAP).fillna("Urban")

    df["vehicle_type_detail"] = df["vehicle_type"].map(VEHICLE_TYPE_MAP).fillna("Other Vehicle")
    df["vehicle_category"] = df["vehicle_type_detail"].map(_collapse_vehicle_category)
    df["vehicle_manoeuvre"] = df["vehicle_manoeuvre"].map(VEHICLE_MANOEUVRE_MAP).fillna("Going Ahead Other")
    df["driver_age_band"] = df["age_band_of_driver"].map(DRIVER_AGE_BAND_MAP).fillna("Unknown")
    df["driver_sex"] = df["sex_of_driver"].map(DRIVER_SEX_MAP).fillna("Unknown")

    # Feature Engineering
    df["season"] = df["month"].map(_month_to_season)
    df["is_weekend"] = df["day_of_week"].isin(["Saturday", "Sunday"]).astype(int)
    df["is_night"] = df["light_condition"].str.startswith("Darkness").astype(int)
    df["is_rush_hour"] = df["hour_of_day"].isin([7, 8, 9, 16, 17, 18]).astype(int)
    df["is_adverse_weather"] = df["weather_condition"].isin([
        "Raining (No High Winds)",
        "Snowing (No High Winds)",
        "Fine + High Winds",
        "Raining + High Winds",
        "Snowing + High Winds",
        "Fog or Mist",
    ]).astype(int)
    df["is_slippery_surface"] = df["road_surface"].isin([
        "Wet or Damp", "Snow", "Frost or Ice", "Flood (>3cm)", "Oil or Diesel", "Mud",
    ]).astype(int)
    df["is_vulnerable_vehicle"] = df["vehicle_category"].isin(["Motorcycle", "Pedal Cycle"]).astype(int)
    df["high_speed_flag"] = (df["speed_limit_mph"] >= 60).astype(int)

    # Cyclical encodings for temporal signals
    df["hour_sin"] = np.sin(2 * math.pi * df["hour_of_day"] / 24.0).round(5)
    df["hour_cos"] = np.cos(2 * math.pi * df["hour_of_day"] / 24.0).round(5)
    df["month_sin"] = np.sin(2 * math.pi * df["month"] / 12.0).round(5)
    df["month_cos"] = np.cos(2 * math.pi * df["month"] / 12.0).round(5)

    # Retain number_of_casualties ONLY for descriptive analytics (never fed to ML models!)
    keep_cols = [
        "collision_index",
        "date_iso",
        "region",
        "latitude",
        "longitude",
        "day_of_week",
        "month",
        "season",
        "hour_of_day",
        "road_class",
        "road_type",
        "speed_limit_mph",
        "junction_detail",
        "junction_control",
        "light_condition",
        "weather_condition",
        "road_surface",
        "urban_or_rural",
        "vehicle_category",
        "vehicle_type_detail",
        "vehicle_manoeuvre",
        "vehicle_age_years",
        "driver_age_band",
        "driver_sex",
        "number_of_vehicles",
        "number_of_casualties",
        "is_weekend",
        "is_night",
        "is_rush_hour",
        "is_adverse_weather",
        "is_slippery_surface",
        "is_vulnerable_vehicle",
        "high_speed_flag",
        "hour_sin",
        "hour_cos",
        "month_sin",
        "month_cos",
        "accident_severity",
    ]
    clean_df = df[keep_cols].copy()
    clean_df["latitude"] = clean_df["latitude"].round(6)
    clean_df["longitude"] = clean_df["longitude"].round(6)
    clean_df["number_of_casualties"] = pd.to_numeric(clean_df["number_of_casualties"], errors="coerce").fillna(1).astype(int)

    clean_df.to_csv(CLEAN_DATA_CSV, index=False)
    print(f"Saved cleaned dataset: {CLEAN_DATA_CSV} ({len(clean_df):,} rows, {clean_df.shape[1]} columns)")

    # Severity distribution & class imbalance ratio
    sev_counts = clean_df["accident_severity"].value_counts().reindex(SEVERITY_ORDER, fill_value=0)
    sev_pct = (sev_counts / len(clean_df) * 100).round(2)

    # Statistical significance tests (Chi-square for categorical vs severity)
    stat_tests = []
    for col in ["weather_condition", "road_surface", "light_condition", "road_type", "urban_or_rural", "vehicle_category", "day_of_week"]:
        ct = pd.crosstab(clean_df[col], clean_df["accident_severity"])
        chi2, p_val, dof, _ = stats.chi2_contingency(ct)
        n = ct.sum().sum()
        k = min(ct.shape) - 1
        cramers_v = math.sqrt(chi2 / (n * k)) if k > 0 and n > 0 else 0.0
        stat_tests.append({
            "feature": col,
            "chi2": round(float(chi2), 2),
            "dof": int(dof),
            "p_value": float(f"{p_val:.3e}"),
            "cramers_v": round(float(cramers_v), 4),
            "significant_005": bool(p_val < 0.05),
        })
    stat_tests.sort(key=lambda x: x["cramers_v"], reverse=True)

    # Quality report
    quality_report: dict[str, Any] = {
        "dataset_name": "UK DfT STATS19 Road Casualty Statistics (2023)",
        "source_url": "https://data.dft.gov.uk/road-accidents-safety-data/dft-road-casualty-statistics-collision-2023.csv",
        "license": "Open Government Licence v3.0 (OGL)",
        "raw_collision_rows": raw_collision_rows,
        "raw_collision_columns": raw_collision_cols,
        "raw_vehicle_rows": raw_vehicle_rows,
        "cleaned_rows": int(len(clean_df)),
        "cleaned_columns": int(clean_df.shape[1]),
        "duplicates_removed": dupes_removed,
        "invalid_geo_or_target_removed": invalid_geo_or_target_removed,
        "raw_missing_counts": raw_missing_counts,
        "raw_sentinel_minus1_counts": raw_sentinel_counts,
        "excluded_leakage_columns": EXCLUDED_LEAKAGE_COLUMNS,
        "post_cleaning_missing": int(clean_df.isna().sum().sum()),
        "severity_distribution": {
            k: {"count": int(sev_counts[k]), "percentage": float(sev_pct[k])}
            for k in SEVERITY_ORDER
        },
        "imbalance_ratio_majority_to_minority": round(float(sev_counts["Slight"] / max(1, sev_counts["Fatal"])), 2),
        "coordinate_bounds": {
            "lat_min": round(float(clean_df["latitude"].min()), 4),
            "lat_max": round(float(clean_df["latitude"].max()), 4),
            "lon_min": round(float(clean_df["longitude"].min()), 4),
            "lon_max": round(float(clean_df["longitude"].max()), 4),
        },
        "chi_square_tests": stat_tests,
        "date_range": {
            "start": str(clean_df["date_iso"].min()),
            "end": str(clean_df["date_iso"].max()),
        },
        "regions_count": int(clean_df["region"].nunique()),
        "total_casualties_recorded": int(clean_df["number_of_casualties"].sum()),
    }
    QUALITY_REPORT_JSON.write_text(json.dumps(quality_report, indent=2), encoding="utf-8")

    # Precomputed EDA summary JSON for fast initial loads
    eda_summary = build_eda_summary(clean_df)
    EDA_SUMMARY_JSON.write_text(json.dumps(eda_summary, indent=2), encoding="utf-8")

    # Generate static Matplotlib / Seaborn figures for technical reports
    generate_eda_figures(clean_df)

    return clean_df, quality_report


def build_eda_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute real EDA breakdowns used by analytics dashboards and reports."""
    total = int(len(df))
    sev_counts = df["accident_severity"].value_counts().reindex(SEVERITY_ORDER, fill_value=0)
    severe_count = int(sev_counts["Serious"] + sev_counts["Fatal"])

    def _grouped_severity(col: str, order: list[str] | None = None, top_n: int | None = None) -> list[dict[str, Any]]:
        grp = pd.crosstab(df[col], df["accident_severity"]).reindex(columns=SEVERITY_ORDER, fill_value=0)
        grp["total"] = grp.sum(axis=1)
        if order is not None:
            grp = grp.reindex([o for o in order if o in grp.index])
        else:
            grp = grp.sort_values("total", ascending=False)
        if top_n is not None:
            grp = grp.head(top_n)
        rows = []
        for idx, row in grp.iterrows():
            tot = int(row["total"])
            slight = int(row["Slight"])
            serious = int(row["Serious"])
            fatal = int(row["Fatal"])
            rows.append({
                "label": str(idx),
                "total": tot,
                "slight": slight,
                "serious": serious,
                "fatal": fatal,
                "serious_or_fatal_rate": round(((serious + fatal) / tot * 100) if tot else 0.0, 2),
                "fatal_rate": round((fatal / tot * 100) if tot else 0.0, 2),
            })
        return rows

    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    hourly = _grouped_severity("hour_of_day", order=list(range(24)))
    monthly = _grouped_severity("month", order=list(range(1, 13)))

    num_corr_cols = [
        "speed_limit_mph", "number_of_vehicles", "hour_of_day", "month",
        "vehicle_age_years", "is_weekend", "is_night", "is_adverse_weather",
        "is_slippery_surface", "is_vulnerable_vehicle", "high_speed_flag",
    ]
    corr_df = df[num_corr_cols].copy()
    corr_df["severity_ordinal"] = df["accident_severity"].map({"Slight": 0, "Serious": 1, "Fatal": 2})
    corr_matrix = corr_df.corr().fillna(0.0).round(3)

    return {
        "kpis": {
            "total_accidents": total,
            "slight_count": int(sev_counts["Slight"]),
            "serious_count": int(sev_counts["Serious"]),
            "fatal_count": int(sev_counts["Fatal"]),
            "severe_rate_pct": round(severe_count / max(1, total) * 100, 2),
            "fatal_rate_pct": round(int(sev_counts["Fatal"]) / max(1, total) * 100, 2),
            "total_casualties": int(df["number_of_casualties"].sum()),
            "avg_speed_limit_mph": round(float(df["speed_limit_mph"].mean()), 1),
            "night_share_pct": round(float(df["is_night"].mean() * 100), 2),
            "vulnerable_vehicle_pct": round(float(df["is_vulnerable_vehicle"].mean() * 100), 2),
        },
        "severity_breakdown": [
            {"severity": k, "count": int(sev_counts[k]), "pct": round(int(sev_counts[k]) / max(1, total) * 100, 2)}
            for k in SEVERITY_ORDER
        ],
        "by_region": _grouped_severity("region"),
        "by_weather": _grouped_severity("weather_condition"),
        "by_road_type": _grouped_severity("road_type"),
        "by_road_class": _grouped_severity("road_class"),
        "by_road_surface": _grouped_severity("road_surface"),
        "by_light": _grouped_severity("light_condition"),
        "by_vehicle": _grouped_severity("vehicle_category"),
        "by_speed_limit": _grouped_severity("speed_limit_mph", order=[20.0, 30.0, 40.0, 50.0, 60.0, 70.0]),
        "by_urban_rural": _grouped_severity("urban_or_rural"),
        "by_driver_age": _grouped_severity("driver_age_band"),
        "by_day_of_week": _grouped_severity("day_of_week", order=day_order),
        "by_hour": hourly,
        "by_month": monthly,
        "correlation": {
            "labels": list(corr_matrix.columns),
            "matrix": corr_matrix.values.tolist(),
        },
    }


def generate_eda_figures(df: pd.DataFrame) -> None:
    """Save publication-quality Matplotlib/Seaborn diagnostic charts from real data."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Severity distribution + Hourly trend
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sev_counts = df["accident_severity"].value_counts().reindex(SEVERITY_ORDER)
    bars = axes[0].bar(sev_counts.index, sev_counts.values, color=[SEVERITY_COLORS[s] for s in SEVERITY_ORDER])
    axes[0].set_title("STATS19 2023 Accident Severity Distribution", fontweight="bold")
    axes[0].set_ylabel("Number of Collisions")
    for b, val in zip(bars, sev_counts.values):
        axes[0].text(b.get_x() + b.get_width() / 2, val + len(df) * 0.01, f"{val:,}\n({val/len(df)*100:.1f}%)", ha="center", va="bottom", fontsize=9)

    hourly = df.groupby("hour_of_day")["accident_severity"].apply(lambda s: (s.isin(["Serious", "Fatal"])).mean() * 100)
    axes[1].plot(hourly.index, hourly.values, marker="o", color="#ef4444", linewidth=2)
    axes[1].fill_between(hourly.index, hourly.values, alpha=0.12, color="#ef4444")
    axes[1].set_title("Severe (Serious + Fatal) Rate by Hour of Day", fontweight="bold")
    axes[1].set_xlabel("Hour of Day (0-23)")
    axes[1].set_ylabel("Severe Collision Rate (%)")
    axes[1].set_xticks(range(0, 24, 2))
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_severity_and_hourly.png", dpi=140)
    plt.close(fig)

    # 2. Road Type & Speed Limit vs Severe Rate
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    rt = df.groupby("road_type")["accident_severity"].apply(lambda s: (s.isin(["Serious", "Fatal"])).mean() * 100).sort_values()
    axes[0].barh(rt.index, rt.values, color="#3b82f6")
    axes[0].set_title("Severe Collision Rate by Road Type (%)", fontweight="bold")
    axes[0].set_xlabel("Serious + Fatal (%)")

    sp = df.groupby("speed_limit_mph")["accident_severity"].apply(lambda s: (s.isin(["Serious", "Fatal"])).mean() * 100)
    axes[1].bar(sp.index.astype(int).astype(str), sp.values, color="#f59e0b")
    axes[1].set_title("Severe Collision Rate by Speed Limit (mph)", fontweight="bold")
    axes[1].set_xlabel("Speed Limit (mph)")
    axes[1].set_ylabel("Serious + Fatal (%)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_road_and_speed.png", dpi=140)
    plt.close(fig)

    # 3. Correlation Heatmap
    corr_cols = [
        "speed_limit_mph", "number_of_vehicles", "hour_of_day", "month",
        "vehicle_age_years", "is_weekend", "is_night", "is_adverse_weather",
        "is_slippery_surface", "is_vulnerable_vehicle", "high_speed_flag",
    ]
    tmp = df[corr_cols].copy()
    tmp["severity_ord"] = df["accident_severity"].map({"Slight": 0, "Serious": 1, "Fatal": 2})
    fig, ax = plt.subplots(figsize=(10, 7.5))
    sns.heatmap(tmp.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, square=True, cbar_kws={"shrink": 0.8})
    ax.set_title("Feature Correlation Matrix (STATS19 2023)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_correlation_heatmap.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    load_and_clean_data()

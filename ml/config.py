"""Configuration and official UK DfT STATS19 2023 code mappings for RAKSHAK AI."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RAW_COLLISION_CSV = DATA_RAW_DIR / "dft_collision_2023.csv"
RAW_VEHICLE_CSV = DATA_RAW_DIR / "dft_vehicle_2023.csv"
CLEAN_DATA_CSV = DATA_PROCESSED_DIR / "rakshak_accidents_clean.csv"
QUALITY_REPORT_JSON = DATA_PROCESSED_DIR / "data_quality_report.json"
EDA_SUMMARY_JSON = DATA_PROCESSED_DIR / "eda_summary.json"
HOTSPOTS_GEOJSON = DATA_PROCESSED_DIR / "hotspots_geojson.json"
FOLIUM_MAP_HTML = DATA_PROCESSED_DIR / "accident_hotspots_map.html"

PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
CHAMPION_MODEL_PATH = MODELS_DIR / "champion_model.joblib"
MODEL_COMPARISON_JSON = MODELS_DIR / "model_comparison.json"
FEATURE_IMPORTANCE_JSON = MODELS_DIR / "feature_importance.json"
ANN_MODEL_PATH = MODELS_DIR / "ann_model.keras"
ANN_HISTORY_JSON = MODELS_DIR / "ann_history.json"
BACKGROUND_SAMPLE_PATH = MODELS_DIR / "background_sample.joblib"
MODEL_METADATA_JSON = MODELS_DIR / "model_metadata.json"

RANDOM_STATE = 42
SEVERITY_ORDER = ["Slight", "Serious", "Fatal"]

# Official STATS19 collision_severity mapping (1=Fatal, 2=Serious, 3=Slight)
SEVERITY_MAP = {1: "Fatal", 2: "Serious", 3: "Slight"}
# Numeric index aligned with SEVERITY_ORDER: Slight=0, Serious=1, Fatal=2
SEVERITY_TO_INT = {"Slight": 0, "Serious": 1, "Fatal": 2}
INT_TO_SEVERITY = {0: "Slight", 1: "Serious", 2: "Fatal"}

POLICE_FORCE_REGION = {
    1: "Greater London", 48: "Greater London",
    4: "North West", 5: "North West", 6: "North West", 7: "North West", 3: "North West",
    10: "North East", 11: "North East", 17: "North East",
    12: "Yorkshire & Humber", 13: "Yorkshire & Humber", 14: "Yorkshire & Humber", 16: "Yorkshire & Humber",
    20: "West Midlands", 21: "West Midlands", 22: "West Midlands", 23: "West Midlands",
    30: "East Midlands", 31: "East Midlands", 32: "East Midlands", 33: "East Midlands", 34: "East Midlands",
    35: "East of England", 36: "East of England", 37: "East of England", 40: "East of England", 41: "East of England", 42: "East of England",
    43: "South East", 44: "South East", 45: "South East", 46: "South East", 47: "South East",
    50: "South West", 52: "South West", 53: "South West", 54: "South West", 55: "South West",
    60: "Wales", 61: "Wales", 62: "Wales", 63: "Wales",
    91: "Scotland", 92: "Scotland", 93: "Scotland", 94: "Scotland", 95: "Scotland",
    96: "Scotland", 97: "Scotland", 98: "Scotland", 99: "Scotland",
}

DAY_OF_WEEK_MAP = {
    1: "Sunday", 2: "Monday", 3: "Tuesday", 4: "Wednesday",
    5: "Thursday", 6: "Friday", 7: "Saturday",
}

ROAD_TYPE_MAP = {
    1: "Roundabout",
    2: "One-way Street",
    3: "Dual Carriageway",
    6: "Single Carriageway",
    7: "Slip Road",
    9: "Unknown",
    12: "One-way / Slip Road",
}

FIRST_ROAD_CLASS_MAP = {
    1: "Motorway (M)",
    2: "A(M) Road",
    3: "A Road",
    4: "B Road",
    5: "C Road",
    6: "Unclassified",
}

LIGHT_CONDITION_MAP = {
    1: "Daylight",
    4: "Darkness - Lights Lit",
    5: "Darkness - Lights Unlit",
    6: "Darkness - No Lighting",
    7: "Darkness - Lighting Unknown",
}

WEATHER_CONDITION_MAP = {
    1: "Fine (No High Winds)",
    2: "Raining (No High Winds)",
    3: "Snowing (No High Winds)",
    4: "Fine + High Winds",
    5: "Raining + High Winds",
    6: "Snowing + High Winds",
    7: "Fog or Mist",
    8: "Other",
    9: "Unknown",
}

ROAD_SURFACE_MAP = {
    1: "Dry",
    2: "Wet or Damp",
    3: "Snow",
    4: "Frost or Ice",
    5: "Flood (>3cm)",
    6: "Oil or Diesel",
    7: "Mud",
}

JUNCTION_DETAIL_MAP = {
    0: "Not at Junction",
    1: "Roundabout",
    2: "Mini-roundabout",
    3: "T or Staggered Junction",
    5: "Slip Road",
    6: "Crossroads",
    7: "More than 4 Arms",
    8: "Private Drive",
    9: "Other Junction",
    13: "T or Staggered Junction",
    16: "Crossroads",
    17: "Other Junction",
    18: "Private Drive",
    19: "Other Junction",
}

JUNCTION_CONTROL_MAP = {
    0: "Not at Junction",
    1: "Authorised Person",
    2: "Auto Traffic Signal",
    3: "Stop Sign",
    4: "Give Way or Uncontrolled",
    9: "Unknown",
}

URBAN_RURAL_MAP = {
    1: "Urban",
    2: "Rural",
}

VEHICLE_TYPE_MAP = {
    1: "Pedal Cycle",
    2: "Motorcycle (<=50cc)",
    3: "Motorcycle (<=125cc)",
    4: "Motorcycle (125-500cc)",
    5: "Motorcycle (>500cc)",
    8: "Taxi / Private Hire",
    9: "Car",
    10: "Minibus",
    11: "Bus or Coach",
    16: "Ridden Horse",
    17: "Agricultural Vehicle",
    18: "Tram / Light Rail",
    19: "Van / Light Goods",
    20: "Medium Goods (3.5-7.5t)",
    21: "Heavy Goods (>=7.5t)",
    22: "Mobility Scooter",
    23: "Electric Motorcycle",
    90: "Other Vehicle",
    97: "Motorcycle (Unknown cc)",
    98: "Goods Vehicle (Unknown)",
}

DRIVER_AGE_BAND_MAP = {
    1: "0-5", 2: "6-10", 3: "11-15", 4: "16-20",
    5: "21-25", 6: "26-35", 7: "36-45", 8: "46-55",
    9: "56-65", 10: "66-75", 11: "Over 75",
}

VEHICLE_MANOEUVRE_MAP = {
    1: "Reversing",
    2: "Parked",
    3: "Waiting to Go",
    4: "Slowing or Stopping",
    5: "Moving Off",
    6: "U-turn",
    7: "Turning Left",
    8: "Waiting to Turn Left",
    9: "Turning Right",
    10: "Waiting to Turn Right",
    11: "Changing Lane Left",
    12: "Changing Lane Right",
    13: "Overtaking Moving (Offside)",
    14: "Overtaking Static (Offside)",
    15: "Overtaking (Nearside)",
    16: "Going Ahead Left Bend",
    17: "Going Ahead Right Bend",
    18: "Going Ahead Other",
    19: "Going Ahead Other",
}

DRIVER_SEX_MAP = {
    1: "Male",
    2: "Female",
    3: "Unknown",
}

# Strictly pre-outcome / scene-observable input features (NO post-outcome leakage!)
EXCLUDED_LEAKAGE_COLUMNS = [
    "number_of_casualties",
    "did_police_officer_attend_scene_of_accident",
    "enhanced_severity_collision",
    "collision_injury_based",
    "collision_adjusted_severity_serious",
    "collision_adjusted_severity_slight",
]

CATEGORICAL_FEATURES = [
    "region",
    "day_of_week",
    "road_class",
    "road_type",
    "junction_detail",
    "junction_control",
    "light_condition",
    "weather_condition",
    "road_surface",
    "urban_or_rural",
    "vehicle_category",
    "vehicle_manoeuvre",
    "driver_age_band",
    "driver_sex",
    "season",
]

NUMERIC_FEATURES = [
    "latitude",
    "longitude",
    "speed_limit_mph",
    "number_of_vehicles",
    "hour_of_day",
    "month",
    "vehicle_age_years",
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
]

ALL_MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

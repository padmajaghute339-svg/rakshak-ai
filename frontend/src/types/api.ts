export interface HealthResponse {
  status: string;
  service: string;
  database_connected: boolean;
  database_dialect: string;
  model_loaded: boolean;
  ann_loaded: boolean;
  dataset_rows: number;
  details: {
    champion_model?: string;
    db_status?: string;
    environment?: string;
  };
}

export interface GroupRow {
  label: string | number;
  total: number;
  slight: number;
  serious: number;
  fatal: number;
  serious_or_fatal_rate: number;
  fatal_rate: number;
}

export interface AnalyticsResponse {
  kpis: {
    total_accidents: number;
    slight_count: number;
    serious_count: number;
    fatal_count: number;
    severe_rate_pct: number;
    fatal_rate_pct: number;
    total_casualties: number;
    avg_speed_limit_mph: number;
    night_share_pct: number;
    vulnerable_vehicle_pct: number;
  };
  severity_breakdown: Array<{ severity: string; count: number; pct: number }>;
  by_region: GroupRow[];
  by_weather: GroupRow[];
  by_road_type: GroupRow[];
  by_road_class: GroupRow[];
  by_road_surface: GroupRow[];
  by_light: GroupRow[];
  by_vehicle: GroupRow[];
  by_speed_limit: GroupRow[];
  by_urban_rural: GroupRow[];
  by_driver_age: GroupRow[];
  by_day_of_week: GroupRow[];
  by_hour: GroupRow[];
  by_month: GroupRow[];
  correlation: {
    labels: string[];
    matrix: number[][];
  };
  filters_applied: Record<string, string | null | undefined>;
  filter_options: {
    regions?: string[];
    severities?: string[];
    weather_conditions?: string[];
    road_types?: string[];
    light_conditions?: string[];
    urban_or_rural?: string[];
    days_of_week?: string[];
    vehicle_categories?: string[];
  };
}

export interface PredictionPayload {
  region: string;
  latitude: number;
  longitude: number;
  day_of_week: string;
  month: number;
  hour_of_day: number;
  road_class: string;
  road_type: string;
  speed_limit_mph: number;
  junction_detail: string;
  junction_control: string;
  light_condition: string;
  weather_condition: string;
  road_surface: string;
  urban_or_rural: string;
  vehicle_category: string;
  vehicle_manoeuvre: string;
  vehicle_age_years: number;
  driver_age_band: string;
  driver_sex: string;
  number_of_vehicles: number;
  model_choice: 'champion' | 'ann';
}

export interface FeatureContribution {
  feature: string;
  label: string;
  contribution: number;
  direction: 'increases_risk' | 'decreases_risk';
}

export interface PredictionResponse {
  prediction_id: number | null;
  predicted_severity: 'Slight' | 'Serious' | 'Fatal';
  confidence: number;
  probabilities: {
    Slight: number;
    Serious: number;
    Fatal: number;
  };
  risk_level: string;
  model_used: string;
  top_contributors: FeatureContribution[];
  explanation_summary: string;
  causation_note: string;
}

export interface PerClassMetrics {
  precision: number;
  recall: number;
  f1_score: number;
  support: number;
}

export interface ModelBenchmarkRow {
  model_name: string;
  model_family: string;
  imbalance_strategy: string;
  cv_macro_f1_mean: number | null;
  cv_macro_f1_std: number | null;
  train_time_sec: number;
  accuracy: number;
  balanced_accuracy: number;
  macro_f1: number;
  weighted_f1: number;
  macro_precision: number;
  macro_recall: number;
  roc_auc_ovr: number;
  severe_or_fatal_roc_auc: number;
  severe_recall: number;
  log_loss: number;
  selection_score: number;
  tuned?: boolean;
  per_class: Record<string, PerClassMetrics>;
  confusion_matrix: number[][];
}

export interface ModelPerformanceResponse {
  champion_model: string;
  selection_criterion: string;
  full_dataset_rows: number;
  modeling_sample_rows: number;
  train_rows: number;
  test_rows: number;
  transformed_feature_count: number;
  smote_train_rows: number;
  class_weights_train: Record<string, number>;
  hyperparameter_tuning?: {
    base_model: string;
    best_params?: Record<string, string | number>;
    tuned_cv_macro_f1?: number;
    tuned_test_macro_f1?: number;
    improved?: boolean;
  };
  deep_learning_comparison?: {
    ann_selection_score: number;
    ann_macro_f1: number;
    best_classical_model: string;
    best_classical_score: number;
    best_classical_macro_f1: number;
    ann_outperforms_best_classical: boolean;
    summary: string;
  };
  models: ModelBenchmarkRow[];
  ann_training?: {
    architecture?: {
      framework: string;
      layers: string[];
      optimizer: string;
      loss: string;
      early_stopping: string;
      total_params: number;
    };
    epochs_run: number;
    train_time_sec: number;
    loss: number[];
    val_loss: number[];
    accuracy: number[];
    val_accuracy: number[];
    test_metrics?: {
      confusion_matrix: number[][];
      per_class: Record<string, PerClassMetrics>;
      macro_f1: number;
      severe_or_fatal_roc_auc: number;
    };
  };
}

export interface FeatureImportanceResponse {
  champion_model: string;
  method: string;
  samples_explained: number;
  top_encoded_features: Array<{
    feature: string;
    label: string;
    importance: number;
    shap_slight?: number;
    shap_serious?: number;
    shap_fatal?: number;
  }>;
  grouped_features: Array<{
    feature: string;
    label: string;
    importance: number;
  }>;
  native_model_importance: Array<{
    feature: string;
    label: string;
    importance: number;
  }>;
  causation_disclaimer: string;
}

export interface AccidentMapPoint {
  id: string;
  lat: number;
  lon: number;
  severity: 'Slight' | 'Serious' | 'Fatal';
  region: string;
  road_type: string;
  road_class: string;
  weather: string;
  light: string;
  speed_limit_mph: number;
  date: string;
}

export interface HotspotItem {
  cluster_id: number;
  latitude: number;
  longitude: number;
  region: string;
  dominant_road_type: string;
  avg_speed_limit_mph: number;
  total_severe: number;
  serious_count: number;
  fatal_count: number;
  risk_score: number;
}

export interface AccidentMapResponse {
  total_matching: number;
  points_returned: number;
  coordinate_source: string;
  points: AccidentMapPoint[];
  hotspots: HotspotItem[];
  hotspot_metadata: {
    method?: string;
    eps_km?: number;
    min_samples?: number;
    total_severe_points_analyzed?: number;
    total_clusters_found?: number;
    crs?: string;
  };
  region_summary: Array<{
    region: string;
    total: number;
    serious: number;
    fatal: number;
    severe_rate_pct: number;
    center_lat: number;
    center_lon: number;
  }>;
  road_summary: Array<{
    road_type: string;
    total: number;
    serious: number;
    fatal: number;
    severe_rate_pct: number;
  }>;
  folium_map_available: boolean;
  filter_options: AnalyticsResponse['filter_options'];
}

export interface DatasetInfoResponse {
  dataset_name: string;
  source_url: string;
  license: string;
  raw_collision_rows: number;
  raw_collision_columns: number;
  raw_vehicle_rows: number;
  cleaned_rows: number;
  cleaned_columns: number;
  duplicates_removed: number;
  invalid_geo_or_target_removed: number;
  raw_missing_counts: Record<string, number>;
  raw_sentinel_minus1_counts: Record<string, number>;
  excluded_leakage_columns: string[];
  post_cleaning_missing: number;
  severity_distribution: Record<string, { count: number; percentage: number }>;
  imbalance_ratio_majority_to_minority: number;
  coordinate_bounds: { lat_min: number; lat_max: number; lon_min: number; lon_max: number };
  chi_square_tests: Array<{
    feature: string;
    chi2: number;
    dof: number;
    p_value: number;
    cramers_v: number;
    significant_005: boolean;
  }>;
  date_range: { start: string; end: string };
  regions_count: number;
  total_casualties_recorded: number;
  champion_model?: string;
  feature_schema?: {
    categorical_features: string[];
    numeric_features: string[];
    categorical_options: Record<string, string[]>;
    numeric_defaults: Record<string, number>;
    numeric_ranges: Record<string, { min: number; max: number }>;
  };
}

export interface PredictionHistoryItem {
  id: number;
  model_used: string;
  predicted_severity: string;
  prob_slight: number;
  prob_serious: number;
  prob_fatal: number;
  confidence: number;
  region: string | null;
  speed_limit_mph: number | null;
  created_at: string | null;
}

export interface ReportItem {
  id: number;
  title: string;
  file_name: string;
  file_size_bytes: number;
  filter_region: string | null;
  download_url?: string;
  created_at: string | null;
}

export interface AuthUser {
  id: number;
  email: string;
  full_name: string;
  role: string;
}

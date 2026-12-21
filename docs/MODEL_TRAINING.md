# Model Training & Evaluation Documentation

## Pipeline Execution
From the project root (`rakshak-ai/`):

```bash
python -m ml.run_pipeline
```

This runs five deterministic stages:
1. **`ml.data_pipeline`**: Loads raw STATS19 2023 collision + vehicle CSVs, cleans missing/sentinel `-1` values, deduplicates collisions, removes invalid coordinates, engineers cyclical & domain risk features (`is_night`, `is_weekend`, `is_rush_hour`, `is_adverse_weather`, `is_slippery_surface`, `is_vulnerable_vehicle`, `high_speed_flag`, `season`), runs Chi-square independence tests, exports `rakshak_accidents_clean.csv`, `data_quality_report.json`, `eda_summary.json`, and Matplotlib/Seaborn PNG figures.
2. **`ml.geo_analytics`**: Builds a GeoPandas `GeoDataFrame` (`EPSG:4326`), identifies severe accident clusters using Haversine `DBSCAN`, saves `hotspots_geojson.json`, and renders an interactive Folium OpenStreetMap + HeatMap HTML artifact.
3. **`ml.train_models`**: Fits a leak-free `ColumnTransformer` (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`), evaluates **9 classical ML classifiers** (`Logistic Regression`, `Decision Tree`, `Random Forest`, `Gradient Boosting`, `XGBoost`, `LightGBM`, `CatBoost`, `SVM`, `KNN`) using stratified cross-validation, class weights, `SMOTE` (`imbalanced-learn`), and `RandomizedSearchCV` tuning. Selects and serializes the champion model prioritizing Macro F1 + Severe ROC-AUC + Severe Recall.
4. **`ml.train_ann`**: Trains a TensorFlow/Keras tabular Artificial Neural Network (`Input → Dense(192)+BN+ReLU+Dropout → Dense(96)+BN+ReLU+Dropout → Dense(48)+ReLU+Dropout → Softmax(3)`, `Adam`, `EarlyStopping`, `ReduceLROnPlateau`), saves training/validation curves and evaluates fairly against all classical ML models.
5. **`ml.explainability`**: Computes global SHAP feature attributions (`TreeExplainer` / `KernelExplainer` fallback) and saves `feature_importance.json` for instant dashboard and API serving.

## Reproducibility
- Global random seed: `42`
- Stratification: Target `accident_severity` (`Slight`, `Serious`, `Fatal`)
- Full dataset retained for EDA, analytics, and geospatial mapping; stratified `30,000`-row modeling sample (`24,000` train / `6,000` test) used for fair multi-model CPU benchmarking across all 10 architectures.

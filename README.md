# RAKSHAK AI — Road Accident Severity Prediction & Safety Analytics

An end-to-end, full-stack AI/ML platform for road accident severity prediction, explainable AI (SHAP), geospatial hotspot detection, and statistical safety analytics — trained and served on **official UK Department for Transport (DfT) STATS19 2023** real collision and vehicle records.

## Live Deployment
- **Frontend (React + Render Static Site):** https://rakshak-ai-e0kd.onrender.com
- **Backend API (FastAPI + Docker on Render):** https://rakshak-ai-backend-1vxq.onrender.com
- **Interactive API Docs (Swagger):** https://rakshak-ai-backend-1vxq.onrender.com/docs
- **Health Check:** https://rakshak-ai-backend-1vxq.onrender.com/api/health
- **Database:** Managed PostgreSQL (`rakshak-postgres` on Render)

## Architecture & Technology Stack
- **Frontend:** React 19, TypeScript, Tailwind CSS v4, Framer Motion, Lucide React, Recharts, Plotly.js, React Router, Axios
- **Backend:** Python 3.12, FastAPI, Pydantic v2, SQLAlchemy 2, REST APIs, PostgreSQL (`psycopg2-binary`), ReportLab PDF reports, JWT + bcrypt auth
- **Machine Learning:** Scikit-learn, XGBoost, LightGBM, CatBoost, Imbalanced-learn (SMOTE), SciPy (Chi-square & Cramér's V)
  - 9 Classical ML Models: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost, LightGBM, CatBoost, Support Vector Machine, K-Nearest Neighbors
- **Deep Learning:** TensorFlow / Keras Tabular Artificial Neural Network (BatchNorm, ReLU, Dropout, Softmax, Adam, EarlyStopping)
- **Explainable AI:** SHAP global & per-prediction positive/negative feature attributions with explicit correlation vs causation disclaimers
- **Geospatial AI:** GeoPandas, Folium, OpenStreetMap, Haversine DBSCAN clustering, Plotly scatter maps, optional OSMnx helper
- **Data Science:** Pandas, NumPy, Matplotlib, Seaborn, SciPy, Plotly
- **Deployment:** Docker, Docker Compose (PostgreSQL 16 + FastAPI + React/Nginx), Render Blueprint (`render.yaml`), Vercel (`frontend/vercel.json`)

## API Endpoints
| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | System, model, ANN, dataset & DB health check |
| `POST` | `/api/predict` | Live ML/ANN severity prediction + SHAP explanation + DB log |
| `GET` | `/api/predictions/history` | Recent prediction audit logs from database |
| `GET` | `/api/analytics` | Filtered EDA KPIs, weather, road, vehicle, temporal & correlation |
| `GET` | `/api/model-performance` | All 9 ML + Keras ANN metrics, confusion matrices & training curves |
| `GET` | `/api/feature-importance` | Global SHAP & native model feature attributions |
| `GET` | `/api/accident-map` | Filtered real GPS coordinates, regional stats & DBSCAN hotspots |
| `GET` | `/api/accident-map/folium` | Interactive Folium OpenStreetMap HTML heatmap |
| `GET` | `/api/dataset-info` | Data quality report, cleaning stats, leakage audit & Chi-square tests |
| `POST` | `/api/reports/generate` | Generate ReportLab PDF safety audit & save metadata to DB |
| `GET` | `/api/reports/{id}/download` | Download generated PDF report |
| `POST` | `/api/auth/register` / `/login` | Optional JWT + bcrypt analyst authentication |

## Quickstart (Local Development)
```bash
# 1. Run full ML/DL/SHAP/Geospatial pipeline
.venv\Scripts\python.exe -m ml.run_pipeline

# 2. Start FastAPI backend (http://localhost:8000/docs)
.venv\Scripts\uvicorn.exe backend.main:app --reload --port 8000

# 3. Start React frontend (http://localhost:5173)
cd frontend && npm run dev

# 4. Run automated ML & API test suites
.venv\Scripts\pytest.exe -v
```

See [`docs/MODEL_TRAINING.md`](docs/MODEL_TRAINING.md), [`docs/DATA_CARD.md`](docs/DATA_CARD.md), and [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) for full details.

# Deployment Guide — RAKSHAK AI

## Option 1: Docker Compose (Full Stack with PostgreSQL 16)
```bash
cp .env.example .env
# Edit .env with strong JWT_SECRET_KEY and POSTGRES_PASSWORD
docker compose up --build -d
```
- Frontend (React + Nginx): `http://localhost:3000`
- Backend API (FastAPI + Swagger): `http://localhost:8000/docs`
- PostgreSQL 16: `localhost:5432`

## Option 2: Render (Backend + PostgreSQL) + Vercel (Frontend)
1. **Backend & Database (Render):**
   - Push this repository to GitHub.
   - Use [`render.yaml`](../render.yaml) to deploy `rakshak-ai-backend` (Docker) and managed `rakshak-postgres`.
   - Set `CORS_ORIGINS` to your deployed Vercel frontend URL.
2. **Frontend (Vercel):**
   - Import the repo in Vercel and set **Root Directory** to `frontend`.
   - Add environment variable: `VITE_API_BASE_URL=https://<your-render-service>.onrender.com/api`.
   - `frontend/vercel.json` handles SPA client-side routing automatically.

## Security Notes
- Never commit `.env` files, database passwords, or JWT signing keys.
- Rotate `JWT_SECRET_KEY` before production launch.
- Raw collision CSV data is served from disk and **not duplicated** inside PostgreSQL; only metadata, users, prediction logs, report metadata, and application logs are stored in Postgres.

# Changelog

All notable changes to the Real Estate Price Prediction System (Month 6 Capstone) are documented in this file.

## [1.0.0] - 2026-12-03
### Added
- Leak-free preprocessing pipeline (`src/preprocess.py`) with `Total_Rooms` and `Age_Bucket` feature engineering.
- Multi-model benchmarking and MLflow tracking (`src/train.py`) across Ridge Regression, Random Forest, XGBoost, and Neural Net (MLP), selecting XGBoost (`R² = 0.9783`, Test MAE `₹12,51,189.57`).
- FastAPI inference service (`backend/main.py`, `backend/schemas.py`) with `/api/v1/health`, `/api/v1/predict`, `/api/v1/batch`, and `/api/v1/metrics` (Prometheus).
- Interactive Streamlit dashboard (`frontend/app.py`) with INR Price Estimator and Market Analytics tabs.
- Automated `pytest` integration suite (`tests/test_api.py`) and multi-container Docker setup (`Dockerfile.backend`, `Dockerfile.frontend`, `docker-compose.yml`).

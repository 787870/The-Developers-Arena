# Capstone Report: End-to-End Real Estate Price Prediction System

## 1. Executive Summary
This project delivers a production-ready real estate valuation system trained on `house_prices.csv` (300 property listings across City Center, Suburb, and Rural zones). The system pairs an **XGBoost** regression pipeline (`R² = 0.9783`, Test MAE `₹12,51,189.57`) with a validated **FastAPI** inference service, an interactive **Streamlit** dashboard, **Prometheus** observability, automated **pytest** verification, and **Docker Compose** deployment.

## 2. Dataset & Feature Engineering
* **Raw Schema:** `Property_ID`, `Area` (sq. ft.), `Bedrooms`, `Bathrooms`, `Age` (years), `Location`, `Property_Type`, and target `Price` (INR).
* **Engineered Features:**
  * `Total_Rooms = Bedrooms + Bathrooms` to capture overall interior room capacity.
  * `Age_Bucket` (`New`: 0–5 yrs, `Modern`: 6–15 yrs, `Mature`: 16–30 yrs, `Legacy`: >30 yrs) to capture non-linear depreciation effects.
* **Leakage Prevention:** `Property_ID` and target columns are strictly dropped prior to fitting, and all imputation, scaling (`StandardScaler`), and encoding (`OneHotEncoder(handle_unknown="ignore")`) steps are encapsulated inside a single `sklearn.pipeline.Pipeline` fitted exclusively on training folds.

## 3. Model Benchmarking & Selection
Four regression architectures were evaluated using 5-fold cross-validation (`KFold(n_splits=5, shuffle=True, random_state=42)`) and an 80/20 holdout test split, with all runs tracked in MLflow (`month6_real_estate_pricing`):

| Model | Test MAE (INR) | Test RMSE (INR) | Test R² | 5-Fold CV MAE (INR) |
| :--- | :--- | :--- | :--- | :--- |
| **XGBoost (Selected)** | **₹12,51,189.57** | **₹17,58,089.01** | **0.9783** | **₹12,08,453.07** |
| Random Forest | ₹13,65,117.19 | ₹18,34,566.66 | 0.9764 | ₹16,54,579.12 |
| Ridge Regression | ₹22,53,846.07 | ₹29,34,105.73 | 0.9396 | ₹21,02,931.89 |
| Neural Net (MLP) | ₹2,46,02,246.15 | ₹2,73,43,889.76 | -4.2500 | ₹2,49,54,008.58 |

**Key Analytical Findings:**
* **XGBoost** achieved the lowest out-of-sample MAE (`₹12,51,189.57`) and lowest cross-validation error (`₹12,08,453.07`), capturing non-linear interactions between square footage, location tier, and property type.
* **MLPRegressor** failed to converge (`R² = -4.2500`) because raw target values sit in the `₹10^7` range without target normalization, whereas gradient-boosted trees remain scale-invariant on the target variable.

## 4. Production API, UI & Observability
* **FastAPI Service (`backend/main.py`):** Loads `models/production_model.pkl` once via lifespan startup hooks, validates input domains with Pydantic (`schemas.py`), computes ±8% valuation intervals, and serves `/api/v1/predict` and `/api/v1/batch`.
* **Monitoring (`GET /api/v1/metrics`):** Exposes Prometheus metrics tracking request throughput (`real_estate_predictions_total`), failure counts (`real_estate_prediction_errors_total`), and endpoint latency distributions (`real_estate_prediction_latency_seconds`).
* **Streamlit Application (`frontend/app.py`):** Provides a real-time **Price Estimator** tab (formatted in Lakhs/Crores) connected to the FastAPI backend alongside a **Market Analytics** tab powered by Plotly visualizations.

## 5. Verification & Deployment Readiness
* **Automated Testing (`tests/test_api.py`):** All 5 `pytest` integration tests pass, covering service health, single inference, batch scoring, `422` schema validation on invalid inputs, and Prometheus metric exposition.
* **Containerization:** Separate `Dockerfile.backend` and `Dockerfile.frontend` definitions orchestrated via `docker-compose.yml` ensure reproducible multi-container deployment.

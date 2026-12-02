<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/94a49933-cae5-4a5f-a0b4-30d46940814d" /># Real Estate Price Prediction System (Month 6 Capstone)

An end-to-end machine learning pipeline featuring a FastAPI inference service, Streamlit dashboard, Docker containerization, and Prometheus metrics for real estate price estimation in Indian Rupees (₹).

---

## 📊 Model Benchmark

Dataset: `data/house_prices.csv`

| Model | Test MAE | Test RMSE | R² | 5-Fold CV MAE |
| :--- | :--- | :--- | :--- | :--- |
| **XGBoost (Production)** | **₹12,51,189.57** | **₹17,58,089.01** | **0.9783** | **₹12,08,453.07** |
| Random Forest | ₹13,65,117.19 | ₹18,34,566.66 | 0.9764 | ₹16,54,579.12 |
| Ridge Regression | ₹22,53,846.07 | ₹29,34,105.73 | 0.9396 | ₹21,02,931.89 |
| Neural Net (MLP) | ₹2,46,02,246.15 | ₹2,73,43,889.76 | -4.2500 | ₹2,49,54,008.58 |

---

## 🏗️ Architecture & Project Structure

```text
Month 6/
│
├── backend/
│   ├── __init__.py
│   ├── main.py                  # FastAPI endpoints & Prometheus metrics
│   └── schemas.py               # Pydantic request/response validation models
│
├── data/
│   └── house_prices.csv         # Real estate dataset (300 records, 8 features)
│
├── docs/
│   └── capstone_report.md       # Technical methodology & evaluation report
│
├── frontend/
│   └── app.py                   # Streamlit valuation UI & Plotly market analytics
│
├── models/
│   ├── model_metrics.json       # Benchmark evaluation metrics across 4 models
│   └── production_model.pkl     # Serialized XGBoost preprocessing + model pipeline
│
├── src/
│   ├── __init__.py
│   ├── preprocess.py            # Leak-free feature engineering & ColumnTransformer
│   └── train.py                 # 5-fold CV benchmarking & MLflow experiment logging
│
├── tests/
│   ├── __init__.py
│   └── test_api.py              # Pytest suite for health, inference, validation & metrics
│
├── Dockerfile.backend
├── Dockerfile.frontend
├── docker-compose.yml
└── requirements.txt
```

---

## 🔌 API Endpoints

Base path: `/api/v1`

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| GET | `/api/v1/health` | Service readiness and model load verification |
| POST | `/api/v1/predict` | Single property valuation in INR with ±8% confidence bounds |
| POST | `/api/v1/batch` | Batch valuation for up to 100 properties per request |
| GET | `/api/v1/metrics` | Prometheus monitoring metrics |

### Prometheus Metrics

The API exposes the following monitoring metrics:

- `real_estate_predictions_total` – Total number of predictions.
- `real_estate_prediction_errors_total` – Total number of prediction errors.
- `real_estate_prediction_latency_seconds` – Prediction latency histogram.

---

## 🛠️ Local Setup & Execution

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train Models

Train and benchmark the models, log experiments to MLflow, and export the best-performing pipeline.

```bash
python -m src.train
```

### 3. Run Automated Tests

```bash
pytest -v
```

### 4. Start FastAPI Backend

Open Terminal 1:

```bash
uvicorn backend.main:app --reload --port 8000
```

### 5. Start Streamlit Frontend

Open Terminal 2:

```bash
streamlit run frontend/app.py
```

---

## 🐳 Docker Deployment

Build and start the backend and frontend services using Docker Compose.

```bash
docker compose up --build
```

---

## 📚 Technologies Used

- **Programming Language:** Python
- **Machine Learning:** XGBoost, Random Forest, Ridge Regression
- **Deep Learning:** Neural Network (MLP)
- **Data Processing:** Pandas, NumPy, Scikit-learn
- **Experiment Tracking:** MLflow
- **Backend:** FastAPI
- **Frontend:** Streamlit
- **Visualization:** Plotly
- **API Validation:** Pydantic
- **Testing:** Pytest
- **Monitoring:** Prometheus
- **Containerization:** Docker, Docker Compose

---

## 📄 Project Documentation

For detailed information about the project methodology, model benchmarking, architecture, implementation, and evaluation, refer to:

[`docs/capstone_report.md`](docs/capstone_report.md)

---

## 👨‍💻 Author

**A. Mohammed Aslam**

MCA Graduate | Data Analytics & Machine Learning Enthusiast

- **GitHub:** [github.com/787870](https://github.com/787870)
- **LinkedIn:** [linkedin.com/in/mohammed-aslam-a-363568298](https://www.linkedin.com/in/mohammed-aslam-a-363568298)

---

⭐ If you find this project interesting, consider giving the repository a star!

from pathlib import Path
import json
import logging
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.preprocess import add_features, build_preprocessor, load_dataset, split_features_target

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def get_candidate_models() -> dict[str, object]:
    """Return candidate regression models for benchmarking."""
    return {
        "Ridge": Ridge(alpha=10.0),
        "RandomForest": RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            random_state=42,
            n_jobs=-1,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
        ),
        "NeuralNet_MLP": MLPRegressor(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            max_iter=800,
            early_stopping=True,
            random_state=42,
        ),
    }


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute regression metrics in INR and R²."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.clip(np.abs(y_true), 1.0, None))) * 100.0)
    return {"mae": mae, "rmse": rmse, "r2": r2, "mape": mape}


def train_and_select_best(
    data_path: str | Path = "data/house_prices.csv",
    models_dir: str | Path = "models",
    experiment_name: str = "month6_real_estate_pricing",
) -> dict[str, dict[str, float]]:
    """Train all candidate models, log to MLflow, and save best pipeline."""
    mlflow.set_experiment(experiment_name)

    df = load_dataset(data_path)
    df = add_features(df)
    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = build_preprocessor()
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    candidates = get_candidate_models()

    results: dict[str, dict[str, float]] = {}
    pipelines: dict[str, Pipeline] = {}

    for name, estimator in candidates.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )

        cv_mae_scores = -cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="neg_mean_absolute_error",
        )
        cv_mae = float(np.mean(cv_mae_scores))

        pipeline.fit(X_train, y_train)
        test_preds = pipeline.predict(X_test)
        metrics = evaluate_predictions(y_test.to_numpy(), test_preds)
        metrics["cv_mae"] = cv_mae

        with mlflow.start_run(run_name=name):
            mlflow.log_param("model_name", name)
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(
                pipeline,
                name="model",
                serialization_format="pickle",
            )
            
        results[name] = metrics
        pipelines[name] = pipeline
        logger.info(
            "%s -> Test MAE: ₹%.2f | RMSE: ₹%.2f | R²: %.4f | CV MAE: ₹%.2f",
            name,
            metrics["mae"],
            metrics["rmse"],
            metrics["r2"],
            metrics["cv_mae"],
        )

    best_name = min(results, key=lambda k: results[k]["mae"])
    output_dir = Path(models_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_model_path = output_dir / "production_model.pkl"
    joblib.dump(pipelines[best_name], best_model_path)

    metrics_path = output_dir / "model_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump({"best_model": best_name, "models": results}, f, indent=2)

    logger.info("Saved best model (%s) to %s", best_name, best_model_path)
    return results


if __name__ == "__main__":
    train_and_select_best()
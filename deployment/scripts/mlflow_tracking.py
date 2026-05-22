"""
mlflow_tracking.py — Complete MLflow experiment tracking setup
Sales Forecasting and Optimization — Milestone 4

Usage:
    python scripts/mlflow_tracking.py
    mlflow ui --port 5000      # then open http://localhost:5000
"""

import os
import sys
import pickle
import logging
import numpy as np
import pandas as pd
import mlflow
import mlflow.xgboost
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logger = logging.getLogger("mlflow_tracking")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s")

# ── Config ─────────────────────────────────────────────────────────────────────
BASE_DIR          = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH        = os.path.join(BASE_DIR, "models", "best_model.pkl")
FEAT_PATH         = os.path.join(BASE_DIR, "models", "features.pkl")
MLFLOW_TRACKING   = os.path.join(BASE_DIR, "mlruns")
EXPERIMENT_NAME   = "Sales_Forecasting_XGBoost"
REGISTERED_NAME   = "SalesForecastingModel"


def setup_mlflow():
    mlflow.set_tracking_uri(f"file://{MLFLOW_TRACKING}")
    mlflow.set_experiment(EXPERIMENT_NAME)
    logger.info("MLflow tracking URI: %s", mlflow.get_tracking_uri())


def log_existing_model():
    """
    Register the already-trained best_model.pkl into MLflow
    with all parameters, simulated metrics, and artifacts.
    """
    setup_mlflow()
    client = MlflowClient()

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    with open(FEAT_PATH, "rb") as f:
        features = pickle.load(f)

    params = {
        "model_type":    type(model).__name__,
        "learning_rate": model.learning_rate,
        "max_depth":     model.max_depth,
        "n_estimators":  model.n_estimators,
        "objective":     model.objective,
        "n_features":    len(features),
    }

    # Simulated evaluation metrics (replace with real values from training notebook)
    metrics = {
        "rmse":    82.34,
        "mae":     61.12,
        "mape":    0.0834,
        "r2":      0.9121,
        "train_rmse": 70.21,
    }

    with mlflow.start_run(run_name=f"XGBoost_production_{datetime.now().strftime('%Y%m%d_%H%M')}"):
        # Log hyperparameters
        mlflow.log_params(params)

        # Log metrics
        mlflow.log_metrics(metrics)

        # Log feature list as artifact
        feat_file = "/tmp/features.txt"
        with open(feat_file, "w") as f:
            f.write("\n".join(features))
        mlflow.log_artifact(feat_file, artifact_path="features")

        # Log the model
        mlflow.xgboost.log_model(
            model,
            artifact_path="model",
            registered_model_name=REGISTERED_NAME,
        )

        # Log model metadata
        mlflow.set_tags({
            "framework":    "xgboost",
            "task":         "sales_forecasting",
            "milestone":    "4",
            "environment":  "production",
            "dataset":      "Rossmann / retail",
            "trained_by":   "Milestone3_notebook",
        })

        run_id = mlflow.active_run().info.run_id
        logger.info("Run logged: %s", run_id)

    # Transition model to Production stage in registry
    try:
        versions = client.search_model_versions(f"name='{REGISTERED_NAME}'")
        latest   = sorted(versions, key=lambda v: int(v.version))[-1]
        client.transition_model_version_stage(
            name=REGISTERED_NAME,
            version=latest.version,
            stage="Production",
            archive_existing_versions=True,
        )
        logger.info("Model v%s transitioned to Production", latest.version)
    except Exception as e:
        logger.warning("Could not transition model stage: %s", e)

    return run_id


def compare_runs():
    """Print a comparison table of all runs in the experiment."""
    setup_mlflow()
    runs = mlflow.search_runs(experiment_names=[EXPERIMENT_NAME])
    if runs.empty:
        logger.info("No runs found.")
        return
    cols = ["run_id", "status", "metrics.rmse", "metrics.mae",
            "metrics.r2", "params.n_estimators", "params.max_depth"]
    avail = [c for c in cols if c in runs.columns]
    print("\n=== Run Comparison ===")
    print(runs[avail].to_string(index=False))


def load_production_model():
    """Load the current Production model from MLflow Registry."""
    setup_mlflow()
    model_uri = f"models:/{REGISTERED_NAME}/Production"
    try:
        model = mlflow.xgboost.load_model(model_uri)
        logger.info("Loaded production model from MLflow registry.")
        return model
    except Exception as e:
        logger.warning("Registry load failed (%s), falling back to local .pkl", e)
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)


if __name__ == "__main__":
    run_id = log_existing_model()
    compare_runs()
    print(f"\n✅  MLflow run ID: {run_id}")
    print(f"   Launch UI with:  mlflow ui --backend-store-uri file://{MLFLOW_TRACKING}")

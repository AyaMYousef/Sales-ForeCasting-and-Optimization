"""
tests/test_suite.py — Complete test suite for Milestone 4
Sales Forecasting and Optimization

Run:
    pytest tests/ -v
"""

import os
import sys
import json
import pickle
import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.inference import engineer_features, build_prediction_row, SalesForecaster


# ── Fixtures ──────────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def sample_sales():
    """30 days of synthetic daily sales."""
    rng = np.random.default_rng(42)
    return list(1000 + rng.normal(0, 80, 60))


@pytest.fixture(scope="module")
def sample_df(sample_sales):
    end   = datetime.today()
    dates = [end - timedelta(days=len(sample_sales)-1-i) for i in range(len(sample_sales))]
    return pd.DataFrame({"date": dates, "sales": sample_sales})


@pytest.fixture(scope="module")
def forecaster():
    return SalesForecaster.get_instance()


# ── Feature Engineering Tests ─────────────────────────────────────────────────
class TestFeatureEngineering:

    def test_output_columns(self, sample_df):
        feat = engineer_features(sample_df)
        expected = ["dayofweek", "month", "day", "weekofyear", "quarter",
                    "is_weekend", "is_month_start", "is_month_end",
                    "lag_1", "lag_7", "lag_28",
                    "roll_mean_7", "roll_std_7", "roll_mean_28",
                    "diff_1", "diff_7", "pct_change_1"]
        for col in expected:
            assert col in feat.columns, f"Missing feature: {col}"

    def test_lag_values_correct(self, sample_df):
        feat = engineer_features(sample_df)
        # lag_1 at row N should equal sales at row N-1
        assert feat["lag_1"].iloc[10] == pytest.approx(feat["sales"].iloc[9], rel=1e-4)

    def test_is_weekend_binary(self, sample_df):
        feat = engineer_features(sample_df)
        assert set(feat["is_weekend"].dropna().unique()).issubset({0, 1})

    def test_no_negative_rolling_std(self, sample_df):
        feat = engineer_features(sample_df)
        for col in ["roll_std_7", "roll_std_14", "roll_std_28"]:
            assert (feat[col].dropna() >= 0).all()

    def test_output_length(self, sample_df):
        feat = engineer_features(sample_df)
        assert len(feat) == len(sample_df)


# ── Inference Tests ───────────────────────────────────────────────────────────
class TestInference:

    def test_single_prediction_returns_dict(self, forecaster, sample_sales):
        result = forecaster.predict_single(sample_sales, "2024-06-01")
        assert isinstance(result, dict)
        assert "prediction" in result
        assert "lower_95" in result
        assert "upper_95" in result
        assert "date" in result

    def test_prediction_positive(self, forecaster, sample_sales):
        result = forecaster.predict_single(sample_sales, "2024-06-01")
        assert result["prediction"] > 0

    def test_confidence_interval_ordering(self, forecaster, sample_sales):
        result = forecaster.predict_single(sample_sales, "2024-06-01")
        assert result["lower_95"] <= result["prediction"] <= result["upper_95"]

    def test_multi_step_length(self, forecaster, sample_sales):
        results = forecaster.predict_multi_step(sample_sales, "2024-06-01", n_steps=7)
        assert len(results) == 7

    def test_multi_step_consecutive_dates(self, forecaster, sample_sales):
        results = forecaster.predict_multi_step(sample_sales, "2024-06-01", n_steps=5)
        dates = [r["date"] for r in results]
        for i in range(1, len(dates)):
            d1 = datetime.strptime(dates[i-1], "%Y-%m-%d")
            d2 = datetime.strptime(dates[i],   "%Y-%m-%d")
            assert (d2 - d1).days == 1

    def test_insufficient_history_raises(self, forecaster):
        with pytest.raises(ValueError):
            forecaster.predict_single([100.0] * 10, "2024-06-01")

    def test_batch_prediction(self, forecaster, sample_df):
        result = forecaster.predict_batch(sample_df)
        assert isinstance(result, pd.DataFrame)
        assert "prediction" in result.columns
        assert len(result) > 0

    def test_features_loaded(self, forecaster):
        assert len(forecaster.features) == 30

    def test_model_loaded(self, forecaster):
        assert forecaster.model is not None
        assert hasattr(forecaster.model, "predict")


# ── API Tests ────────────────────────────────────────────────────────────────
class TestAPI:

    @pytest.fixture(scope="class")
    def client(self):
        from fastapi.testclient import TestClient
        from app.api import app
        return TestClient(app)

    def test_health_endpoint(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert "model" in body

    def test_predict_endpoint_valid(self, client):
        payload = {
            "recent_sales": [1000.0 + i * 5 for i in range(60)],
            "target_date": "2024-06-15",
        }
        r = client.post("/predict", json=payload)
        assert r.status_code == 200
        body = r.json()
        assert body["prediction"] > 0
        assert body["lower_95"] <= body["prediction"]

    def test_predict_endpoint_too_few_values(self, client):
        payload = {"recent_sales": [100.0] * 10, "target_date": "2024-06-15"}
        r = client.post("/predict", json=payload)
        assert r.status_code in (422,)

    def test_predict_endpoint_bad_date(self, client):
        payload = {"recent_sales": [1000.0] * 60, "target_date": "not-a-date"}
        r = client.post("/predict", json=payload)
        assert r.status_code == 422

    def test_batch_endpoint_valid(self, client):
        payload = {
            "recent_sales": [1000.0 + i * 2 for i in range(60)],
            "start_date": "2024-06-01",
            "n_steps": 5,
        }
        r = client.post("/predict/batch", json=payload)
        assert r.status_code == 200
        assert len(r.json()) == 5

    def test_csv_endpoint_missing_columns(self, client):
        import io
        csv_data = "col1,col2\n1,2\n3,4"
        r = client.post("/predict/csv",
                        files={"file": ("test.csv", io.BytesIO(csv_data.encode()), "text/csv")})
        assert r.status_code == 422

    def test_csv_endpoint_wrong_extension(self, client):
        import io
        r = client.post("/predict/csv",
                        files={"file": ("test.txt", io.BytesIO(b"a,b"), "text/plain")})
        assert r.status_code == 400


# ── Monitoring Tests ──────────────────────────────────────────────────────────
class TestMonitoring:

    def test_drift_detector_ks_no_reference(self):
        from monitoring.monitoring import DriftDetector
        dd = DriftDetector()
        result = dd.ks_test(pd.Series([1, 2, 3]))
        assert result["drift"] is False

    def test_drift_detector_detects_shift(self):
        from monitoring.monitoring import DriftDetector
        dd = DriftDetector()
        ref     = pd.DataFrame({"sales": np.random.normal(1000, 50, 200)})
        shifted = pd.DataFrame({"sales": np.random.normal(2000, 50, 200)})
        dd.set_reference(ref)
        result  = dd.ks_test(shifted["sales"])
        assert result["drift"] is True

    def test_performance_metrics(self):
        from monitoring.monitoring import PerformanceTracker
        pt = PerformanceTracker()
        df = pd.DataFrame({"actual": [100, 200, 300], "prediction": [110, 190, 310]})
        m  = pt.compute_metrics(df)
        assert "rmse" in m
        assert m["rmse"] > 0
        assert m["mae"] > 0

    def test_prediction_logger_roundtrip(self, tmp_path, monkeypatch):
        from monitoring import monitoring as mon
        log_file = str(tmp_path / "preds.jsonl")
        monkeypatch.setattr(mon, "PRED_LOG", log_file)
        from monitoring.monitoring import PredictionLogger
        pl = PredictionLogger()
        pl.log("2024-01-01", 1050.0, actual=1080.0)
        logs = pl.load_logs()
        assert len(logs) == 1
        assert logs["prediction"].iloc[0] == 1050.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

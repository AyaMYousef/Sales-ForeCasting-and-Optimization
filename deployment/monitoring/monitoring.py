"""
monitoring.py — Production monitoring pipeline
Sales Forecasting and Optimization — Milestone 4

Features:
  - Prediction logging to JSONL
  - Statistical drift detection (KS-test)
  - Performance degradation tracking
  - Alert system (console + log file)
"""

import os
import sys
import json
import logging
import warnings
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
from scipy import stats

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_DIR    = os.path.join(BASE_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)

PRED_LOG   = os.path.join(LOG_DIR, "predictions.jsonl")
PERF_LOG   = os.path.join(LOG_DIR, "performance.jsonl")
ALERT_LOG  = os.path.join(LOG_DIR, "alerts.log")

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(LOG_DIR, "monitoring.log")),
    ],
)
logger = logging.getLogger("monitoring")

# ── Alert thresholds ──────────────────────────────────────────────────────────
THRESHOLDS = {
    "rmse_max":       100.0,   # RMSE alert
    "drift_pvalue":   0.05,    # KS-test p-value (below = drift detected)
    "drift_score":    0.4,     # PSI score
    "mae_max":        80.0,
    "min_predictions":10,      # Minimum predictions before drift test
}


# ── Prediction Logger ─────────────────────────────────────────────────────────
class PredictionLogger:
    """Append prediction records to a JSONL log file."""

    def log(self, date: str, prediction: float,
            actual: Optional[float] = None,
            features: Optional[Dict] = None):
        record = {
            "timestamp":  datetime.utcnow().isoformat(),
            "date":       date,
            "prediction": round(prediction, 4),
            "actual":     round(actual, 4) if actual is not None else None,
            "error":      round(actual - prediction, 4) if actual is not None else None,
            "features":   features or {},
        }
        with open(PRED_LOG, "a") as f:
            f.write(json.dumps(record) + "\n")

    def load_logs(self) -> pd.DataFrame:
        if not os.path.exists(PRED_LOG):
            return pd.DataFrame()
        records = []
        with open(PRED_LOG) as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return pd.DataFrame(records) if records else pd.DataFrame()


# ── Drift Detector ────────────────────────────────────────────────────────────
class DriftDetector:
    """
    Detect data drift and concept drift using statistical tests.

    Data drift:    Distribution shift in input features (KS-test).
    Concept drift: Degradation in prediction accuracy over time (RMSE drift).
    """

    def __init__(self, reference_data: Optional[pd.DataFrame] = None):
        self.reference = reference_data

    def set_reference(self, df: pd.DataFrame):
        """Store baseline distribution from training period."""
        self.reference = df.copy()
        logger.info("Reference distribution set: %d rows, columns: %s",
                    len(df), list(df.columns))

    def ks_test(self, current: pd.Series,
                reference: Optional[pd.Series] = None) -> Dict:
        """KS two-sample test between current and reference distributions."""
        ref = reference if reference is not None else (
            self.reference[current.name] if self.reference is not None and
            current.name in self.reference.columns else None
        )
        if ref is None:
            return {"test": "ks", "statistic": None, "p_value": None, "drift": False}

        stat, pval = stats.ks_2samp(ref.dropna(), current.dropna())
        drift = pval < THRESHOLDS["drift_pvalue"]
        return {
            "test":      "ks_2samp",
            "statistic": round(float(stat), 4),
            "p_value":   round(float(pval), 4),
            "drift":     drift,
        }

    def psi_score(self, current: pd.Series,
                  reference: Optional[pd.Series] = None,
                  buckets: int = 10) -> float:
        """
        Population Stability Index.
        PSI < 0.1  → no change
        PSI 0.1-0.25 → slight change
        PSI > 0.25 → significant change
        """
        ref = reference if reference is not None else (
            self.reference[current.name] if self.reference is not None and
            current.name in self.reference.columns else None
        )
        if ref is None:
            return 0.0

        breakpoints = np.linspace(
            min(ref.min(), current.min()),
            max(ref.max(), current.max()),
            buckets + 1,
        )

        def bucket_pct(series):
            counts, _ = np.histogram(series.dropna(), bins=breakpoints)
            pct = counts / counts.sum()
            return np.where(pct == 0, 1e-6, pct)

        ref_pct  = bucket_pct(ref)
        curr_pct = bucket_pct(current)
        psi = np.sum((curr_pct - ref_pct) * np.log(curr_pct / ref_pct))
        return round(float(psi), 4)

    def full_report(self, current_df: pd.DataFrame) -> Dict:
        """Run KS + PSI on numeric columns."""
        results = {}
        if self.reference is None:
            logger.warning("No reference data set for drift detection.")
            return results

        numeric_cols = current_df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if col in self.reference.columns:
                ks   = self.ks_test(current_df[col])
                psi  = self.psi_score(current_df[col])
                results[col] = {**ks, "psi": psi}
        return results


# ── Performance Tracker ───────────────────────────────────────────────────────
class PerformanceTracker:
    """Track RMSE, MAE, MAPE over rolling windows."""

    def compute_metrics(self, df: pd.DataFrame) -> Dict:
        """
        Compute performance metrics from a DataFrame with
        `actual` and `prediction` columns.
        """
        valid = df.dropna(subset=["actual", "prediction"])
        if len(valid) < 2:
            return {}

        errors = valid["actual"] - valid["prediction"]
        rmse   = float(np.sqrt((errors ** 2).mean()))
        mae    = float(errors.abs().mean())
        mape   = float((errors.abs() / valid["actual"].abs().clip(lower=1e-6)).mean()) * 100

        return {
            "n":    len(valid),
            "rmse": round(rmse, 4),
            "mae":  round(mae, 4),
            "mape": round(mape, 4),
        }

    def rolling_rmse(self, df: pd.DataFrame, window: int = 7) -> pd.Series:
        """Return rolling RMSE series."""
        valid = df.dropna(subset=["actual", "prediction"]).copy()
        if valid.empty:
            return pd.Series(dtype=float)
        valid["sq_err"] = (valid["actual"] - valid["prediction"]) ** 2
        return valid["sq_err"].rolling(window).mean().apply(np.sqrt)

    def log_metrics(self, metrics: Dict):
        record = {"timestamp": datetime.utcnow().isoformat(), **metrics}
        with open(PERF_LOG, "a") as f:
            f.write(json.dumps(record) + "\n")


# ── Alert System ──────────────────────────────────────────────────────────────
class AlertSystem:
    """Issue alerts when thresholds are breached."""

    def __init__(self):
        self.alert_handler = logging.FileHandler(ALERT_LOG)
        self.alert_handler.setLevel(logging.WARNING)
        self.alert_logger = logging.getLogger("alerts")
        self.alert_logger.addHandler(self.alert_handler)

    def check_and_alert(self, metrics: Dict, drift_results: Dict) -> List[str]:
        alerts = []

        # Performance alerts
        if "rmse" in metrics and metrics["rmse"] > THRESHOLDS["rmse_max"]:
            msg = (f"🔴 RMSE ALERT: {metrics['rmse']:.1f} exceeds threshold "
                   f"{THRESHOLDS['rmse_max']}")
            alerts.append(msg)
            self.alert_logger.warning(msg)

        if "mae" in metrics and metrics["mae"] > THRESHOLDS["mae_max"]:
            msg = (f"🔴 MAE ALERT: {metrics['mae']:.1f} exceeds threshold "
                   f"{THRESHOLDS['mae_max']}")
            alerts.append(msg)
            self.alert_logger.warning(msg)

        # Drift alerts
        drift_cols = [col for col, res in drift_results.items()
                      if res.get("drift") or res.get("psi", 0) > THRESHOLDS["drift_score"]]
        if drift_cols:
            msg = f"🟠 DRIFT ALERT: Detected in columns: {drift_cols}"
            alerts.append(msg)
            self.alert_logger.warning(msg)

        if not alerts:
            logger.info("✅ All checks passed — no alerts.")

        return alerts


# ── Main monitoring runner ────────────────────────────────────────────────────
class MonitoringPipeline:
    """Orchestrates all monitoring components."""

    def __init__(self):
        self.pred_logger = PredictionLogger()
        self.drift_det   = DriftDetector()
        self.perf_track  = PerformanceTracker()
        self.alert_sys   = AlertSystem()

    def run(self) -> Dict:
        """Run a full monitoring cycle. Returns summary dict."""
        logs = self.pred_logger.load_logs()

        if logs.empty:
            logger.info("No prediction logs found — generating demo data.")
            logs = self._generate_demo_logs()

        # Performance metrics
        metrics = self.perf_track.compute_metrics(logs)
        if metrics:
            self.perf_track.log_metrics(metrics)
            logger.info("Performance — RMSE: %.2f | MAE: %.2f | MAPE: %.2f%%",
                        metrics.get("rmse", 0),
                        metrics.get("mae", 0),
                        metrics.get("mape", 0))

        # Drift detection (simulate reference vs recent)
        drift_results = {}
        if len(logs) >= THRESHOLDS["min_predictions"] * 2:
            mid   = len(logs) // 2
            ref   = logs.iloc[:mid][["prediction"]].copy()
            curr  = logs.iloc[mid:][["prediction"]].copy()
            self.drift_det.set_reference(ref)
            drift_results = self.drift_det.full_report(curr)
            logger.info("Drift results: %s", drift_results)

        # Alerts
        alerts = self.alert_sys.check_and_alert(metrics, drift_results)

        return {
            "timestamp":     datetime.utcnow().isoformat(),
            "n_predictions": len(logs),
            "metrics":       metrics,
            "drift":         drift_results,
            "alerts":        alerts,
        }

    @staticmethod
    def _generate_demo_logs() -> pd.DataFrame:
        """Generate synthetic prediction logs for demonstration."""
        rng = np.random.default_rng(42)
        n   = 60
        dates  = [(datetime.today() - timedelta(days=n-i)).strftime("%Y-%m-%d")
                  for i in range(n)]
        actual = 1000 + rng.normal(0, 80, n)
        pred   = actual + rng.normal(0, 60, n)
        return pd.DataFrame({
            "date":       dates,
            "actual":     np.round(actual, 2),
            "prediction": np.round(pred, 2),
            "timestamp":  [datetime.utcnow().isoformat()] * n,
        })


if __name__ == "__main__":
    pipeline = MonitoringPipeline()
    summary  = pipeline.run()
    print("\n=== Monitoring Summary ===")
    print(json.dumps(summary, indent=2))

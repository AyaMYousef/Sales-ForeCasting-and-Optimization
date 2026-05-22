"""
inference.py — Sales Forecasting Milestone 4
Model: CatBoostRegressor, 23 features, log1p target transform
"""
import os, logging, warnings, pickle
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Dict, Union

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger("inference")

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pkl")
FEAT_PATH  = os.path.join(BASE_DIR, "models", "features.pkl")

MIN_HISTORY      = 60      # lag_60 is the longest lag
SPIKE_THRESHOLD  = 66710.40  # Sales.quantile(0.95) from training data


def load_model():
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    logger.info("Model loaded ▸ %s", type(model).__name__)
    return model


def load_features() -> List[str]:
    with open(FEAT_PATH, "rb") as f:
        features = pickle.load(f)
    logger.info("Features ▸ %d: %s", len(features), features)
    return features


def preprocess_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate transactions to trading-day totals. NO zero-fill for weekends."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], dayfirst=False, format="mixed")
    df["_d"]   = df["date"].dt.normalize()
    daily = (df.groupby("_d", as_index=False)["sales"]
               .sum()
               .rename(columns={"_d": "InvoiceDate", "sales": "Sales"}))
    n = len(df)
    if len(daily) < n:
        logger.info("Aggregated %d transactions → %d daily rows", n, len(daily))
    return daily.sort_values("InvoiceDate").reset_index(drop=True)


def engineer_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Build all 23 features exactly as Milestone 3 notebook cells 80-134."""
    d = daily.copy()
    d["InvoiceDate"] = pd.to_datetime(d["InvoiceDate"])
    d = d.sort_values("InvoiceDate").reset_index(drop=True)
    s = d["Sales"]

    d["dayofweek"]      = d["InvoiceDate"].dt.dayofweek
    d["month"]          = d["InvoiceDate"].dt.month
    d["day"]            = d["InvoiceDate"].dt.day
    d["weekofyear"]     = d["InvoiceDate"].dt.isocalendar().week.astype(int)
    d["quarter"]        = d["InvoiceDate"].dt.quarter
    d["is_weekend"]     = d["dayofweek"].isin([5, 6]).astype(int)
    d["is_month_start"] = (d["day"] <= 5).astype(int)
    d["is_month_end"]   = (d["day"] >= 25).astype(int)

    d["lag_1"]  = s.shift(1)
    d["lag_7"]  = s.shift(7)
    d["lag_14"] = s.shift(14)
    d["lag_28"] = s.shift(28)
    d["lag_30"] = s.shift(30)
    d["lag_60"] = s.shift(60)

    d["rolling_mean_7"]  = s.shift(1).rolling(7).mean()
    d["rolling_mean_14"] = s.shift(1).rolling(14).mean()
    d["rolling_mean_30"] = s.shift(1).rolling(30).mean()
    d["rolling_std_7"]   = s.shift(1).rolling(7).std()
    d["rolling_std_14"]  = s.shift(1).rolling(14).std()

    d["trend_7"]        = d["lag_1"] - d["lag_7"]
    d["is_spike"]       = (s > SPIKE_THRESHOLD).astype(int)
    d["rolling_max_7"]  = s.shift(1).rolling(7).max()
    d["rolling_max_14"] = s.shift(1).rolling(14).max()

    return d


def _drop_invalid(feat_df: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    inf_m = np.isinf(feat_df[features].values).any(axis=1)
    nan_m = feat_df[features].isna().any(axis=1)
    bad   = inf_m | nan_m
    if bad.sum():
        logger.info("Dropped %d warmup/invalid rows", int(bad.sum()))
    return feat_df[~bad].reset_index(drop=True)


def build_prediction_row(recent_sales: List[float],
                          target_date: Union[str, datetime]) -> pd.DataFrame:
    if len(recent_sales) < MIN_HISTORY:
        raise ValueError(f"Need ≥{MIN_HISTORY} values, got {len(recent_sales)}.")
    td    = pd.to_datetime(target_date)
    dates = [td - timedelta(days=len(recent_sales)-i) for i in range(len(recent_sales))]
    hist  = pd.DataFrame({"InvoiceDate": dates, "Sales": recent_sales})
    trg   = pd.DataFrame({"InvoiceDate": [td], "Sales": [np.nan]})
    full  = pd.concat([hist, trg], ignore_index=True)
    return engineer_features(full).iloc[[-1]]


class SalesForecaster:
    _instance = None

    def __init__(self):
        self.model    = load_model()
        self.features = load_features()
        logger.info("SalesForecaster ready. Features(%d): %s  log_target=True",
                    len(self.features), self.features)

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict + expm1 inverse transform (model trained on log1p target)."""
        arr = X.values if isinstance(X, pd.DataFrame) else X
        if np.isnan(arr).any() or np.isinf(arr).any():
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            X   = pd.DataFrame(arr, columns=self.features)
        return np.expm1(self.model.predict(X))

    def predict_single(self, recent_sales, target_date) -> Dict:
        row  = build_prediction_row(recent_sales, target_date)
        pred = max(0.0, float(self._predict(row[self.features])[0]))
        return {"date": str(pd.to_datetime(target_date).date()),
                "prediction": round(pred, 2)}

    def predict_multi_step(self, recent_sales, start_date, n_steps=30) -> List[Dict]:
        start        = pd.to_datetime(start_date)
        rolling_hist = list(recent_sales)
        results      = []
        for step in range(n_steps):
            fd         = start + timedelta(days=step)
            is_weekend = fd.weekday() >= 5
            result     = self.predict_single(rolling_hist, fd)
            results.append(result)
            if not is_weekend:
                rolling_hist.append(result["prediction"])
        return results

    def predict_from_raw(self, df: pd.DataFrame, forecast_days=30) -> Dict:
        daily = preprocess_raw(df)
        if len(daily) < MIN_HISTORY:
            raise ValueError(f"Need ≥{MIN_HISTORY} daily rows, got {len(daily)}.")
        feat  = engineer_features(daily)
        valid = _drop_invalid(feat, self.features)

        hist_preds = np.clip(self._predict(valid[self.features]), 0, None)
        hist_out   = valid[["InvoiceDate","Sales"]].copy()
        hist_out.columns = ["date","sales"]
        hist_out["fitted"] = np.round(hist_preds, 2)

        recent = daily["Sales"].tolist()
        start  = daily["InvoiceDate"].max() + timedelta(days=1)
        fc     = self.predict_multi_step(recent, start, forecast_days)
        fc_df  = pd.DataFrame(fc)
        fc_df["date"] = pd.to_datetime(fc_df["date"])
        return {"history": hist_out, "forecast": fc_df}

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        daily = preprocess_raw(df)
        feat  = engineer_features(daily)
        valid = _drop_invalid(feat, self.features)
        if valid.empty:
            raise ValueError(f"No valid rows. Need ≥{MIN_HISTORY} daily rows.")
        preds = np.clip(self._predict(valid[self.features]), 0, None)
        out = valid[["InvoiceDate"]].copy().rename(columns={"InvoiceDate":"date"})
        out["prediction"] = np.round(preds, 2)
        return out.reset_index(drop=True)

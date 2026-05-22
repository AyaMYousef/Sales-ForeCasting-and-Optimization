"""
api.py — FastAPI REST API for Sales Forecasting (real data schema)
Endpoints:
  GET  /health            — liveness probe
  POST /predict           — single-date forecast
  POST /predict/batch     — multi-step forecast
  POST /predict/csv       — upload real transaction or daily CSV
"""

import io, os, sys, logging, time
from datetime import datetime
from typing import List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.inference import SalesForecaster, preprocess_raw

logger = logging.getLogger("api")

app = FastAPI(
    title="Sales Forecasting API — Milestone 4",
    description="""
XGBoost-powered daily sales forecasting trained on Dec 2009 – Dec 2010 retail data.

**Data Schema** (for CSV upload):
- Transaction-level: `Invoice`, `StockCode`, `date`, `sales`, ... (auto-aggregated to daily)
- Daily-level: `date`, `sales`
    """,
    version="1.0.0",
)

app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

_fc: Optional[SalesForecaster] = None
def get_fc():
    global _fc
    if _fc is None:
        _fc = SalesForecaster.get_instance()
    return _fc

# ── Schemas ───────────────────────────────────────────────────────────────────
class SinglePredictReq(BaseModel):
    recent_sales: List[float] = Field(..., min_items=28,
        description="≥28 daily sales values oldest→newest",
        example=[500.0 + i*20 for i in range(28)])
    target_date: str = Field(..., example="2011-01-15",
        description="ISO date YYYY-MM-DD")

    @validator("target_date")
    def val_date(cls, v):
        try: datetime.strptime(v, "%Y-%m-%d")
        except ValueError: raise ValueError("Use YYYY-MM-DD format")
        return v

class MultiStepReq(BaseModel):
    recent_sales: List[float] = Field(..., min_items=28)
    start_date:   str         = Field(..., example="2011-01-15")
    n_steps:      int         = Field(default=30, ge=1, le=365)

    @validator("start_date")
    def val_date(cls, v):
        try: datetime.strptime(v, "%Y-%m-%d")
        except ValueError: raise ValueError("Use YYYY-MM-DD format")
        return v

class PredResult(BaseModel):
    date:       str
    prediction: float
    lower_95:   float
    upper_95:   float

# ── Middleware ─────────────────────────────────────────────────────────────────
@app.middleware("http")
async def log_req(request: Request, call_next):
    t0 = time.time()
    resp = await call_next(request)
    ms   = round((time.time()-t0)*1000, 1)
    logger.info("%s %s → %d  (%.1f ms)",
                request.method, request.url.path, resp.status_code, ms)
    return resp

@app.exception_handler(Exception)
async def global_exc(request: Request, exc: Exception):
    logger.error("Unhandled: %s", exc, exc_info=True)
    return JSONResponse(status_code=500,
                        content={"error":"Internal server error","detail":str(exc)})

# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/health", tags=["Ops"])
def health():
    fc = get_fc()
    return {"status":"ok","model":type(fc.model).__name__,
            "n_features":len(fc.features),
            "training_period":"Dec 2009 – Dec 2010",
            "timestamp":datetime.utcnow().isoformat()}

@app.post("/predict", response_model=PredResult, tags=["Forecast"])
def predict_single(body: SinglePredictReq):
    try:
        return get_fc().predict_single(body.recent_sales, body.target_date)
    except ValueError as e:
        raise HTTPException(422, str(e))

@app.post("/predict/batch", response_model=List[PredResult], tags=["Forecast"])
def predict_batch(body: MultiStepReq):
    try:
        return get_fc().predict_multi_step(body.recent_sales, body.start_date, body.n_steps)
    except ValueError as e:
        raise HTTPException(422, str(e))

@app.post("/predict/csv", tags=["Forecast"])
async def predict_csv(file: UploadFile = File(...)):
    """
    Upload a CSV in the real retail schema (transaction-level or daily).
    Required columns: `date`, `sales`
    Optional (transaction-level): `Invoice`, `StockCode`, `Quantity`, `Price`, `Country`
    """
    if not file.filename.endswith(".csv"):
        raise HTTPException(400, "Only .csv files accepted.")
    try:
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode("utf-8")))
    except Exception as e:
        raise HTTPException(400, f"CSV parse error: {e}")

    if not {"date","sales"}.issubset(df.columns):
        raise HTTPException(422, "CSV must contain at minimum: `date` and `sales`")

    try:
        result = get_fc().predict_batch(df)
    except ValueError as e:
        raise HTTPException(422, str(e))

    return result.to_dict(orient="records")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.api:app", host="0.0.0.0", port=8000, reload=True)

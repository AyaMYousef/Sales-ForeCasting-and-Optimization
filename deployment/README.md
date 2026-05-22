# Sales Forecasting and Optimization — Milestone 4

**IBM Data Science Track | Digital Egypt Pioneers Initiative**

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Streamlit dashboard
```bash
streamlit run streamlit_app.py
```
Open http://localhost:8501

### 3. Run the FastAPI service
```bash
uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload
```
Open http://localhost:8000/docs

### 4. Run tests
```bash
pytest tests/ -v
```

### 5. Log model to MLflow
```bash
python scripts/mlflow_tracking.py
mlflow ui --port 5000
```

### 6. Docker deployment
```bash
docker-compose up --build
```

## Architecture
- **app/inference.py** — Model loading + feature engineering + prediction
- **app/api.py** — FastAPI REST service
- **streamlit_app.py** — Interactive dashboard
- **monitoring/monitoring.py** — Drift detection + alerting
- **scripts/mlflow_tracking.py** — Experiment tracking
- **dvc.yaml** — Reproducible data/model pipeline

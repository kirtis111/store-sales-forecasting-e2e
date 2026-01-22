from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "lgbm_store_sales.joblib"

FEATURES = [
    "Store",
    "Holiday_Flag",
    "Temperature",
    "Fuel_Price",
    "CPI",
    "Unemployment",
    "year",
    "month",
    "weekofyear",
    "sales_lag_1",
    "sales_lag_2",
    "sales_lag_4",
    "sales_lag_8",
    "sales_roll_mean_4",
    "sales_roll_mean_8",
]

app = FastAPI(title="Store Sales Forecast API", version="1.0")

_model = None

class PredictRequest(BaseModel):
    Store: int = Field(..., ge=1)
    Holiday_Flag: int = Field(..., ge=0, le=1)

    Temperature: float
    Fuel_Price: float
    CPI: float
    Unemployment: float

    year: int
    month: int = Field(..., ge=1, le=12)
    weekofyear: int = Field(..., ge=1, le=53)

    sales_lag_1: float
    sales_lag_2: float
    sales_lag_4: float
    sales_lag_8: float

    sales_roll_mean_4: float
    sales_roll_mean_8: float


class PredictResponse(BaseModel):
    pred_weekly_sales: float


@app.on_event("startup")
def load_model():
    global _model
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at: {MODEL_PATH}. Run: python -m src.models.train")
    _model = joblib.load(MODEL_PATH)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model is not None}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    row = pd.DataFrame([req.model_dump()])
    y_pred = float(_model.predict(row[FEATURES])[0])
    return PredictResponse(pred_weekly_sales=y_pred)

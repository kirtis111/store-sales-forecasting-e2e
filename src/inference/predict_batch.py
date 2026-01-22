from pathlib import Path
import pandas as pd
import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "train_features.parquet"
MODEL_PATH = PROJECT_ROOT / "models" / "lgbm_store_sales.joblib"
OUT_DIR = PROJECT_ROOT / "data" / "predictions"
OUT_DIR.mkdir(parents=True, exist_ok=True)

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

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing features file: {DATA_PATH}")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model file: {MODEL_PATH}. Run train first.")

    df = pd.read_parquet(DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    # Predict on most recent 10% as a "batch"
    n = len(df)
    batch_df = df.iloc[int(n * 0.9):].copy()

    model = joblib.load(MODEL_PATH)
    batch_df["pred_weekly_sales"] = model.predict(batch_df[FEATURES])

    out_path = OUT_DIR / "batch_predictions.csv"
    batch_df[["Store", "Date", "Weekly_Sales", "pred_weekly_sales", "Holiday_Flag"]].to_csv(out_path, index=False)

    print("✅ Saved predictions:", out_path)
    print(batch_df[["Store", "Date", "Weekly_Sales", "pred_weekly_sales"]].head(10).to_string(index=False))

if __name__ == "__main__":
    main()

from pathlib import Path
import pandas as pd
import joblib
from src.models.metrics import wape

# --- Force project root regardless of where command is run from
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "train_features.parquet"
MODEL_PATH = PROJECT_ROOT / "models" / "lgbm_store_sales.joblib"
OUT_DIR = PROJECT_ROOT / "docs"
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

def test_split(df: pd.DataFrame):
    df = df.sort_values("Date").reset_index(drop=True)
    n = len(df)
    test_start = int(n * 0.9)  # last 10%
    return df.iloc[test_start:].copy()

def main():
    print("DATA_PATH:", DATA_PATH)
    print("MODEL_PATH:", MODEL_PATH)
    print("DATA exists?", DATA_PATH.exists())
    print("MODEL exists?", MODEL_PATH.exists())

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing features parquet: {DATA_PATH}")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing trained model: {MODEL_PATH}. Run: python -m src.models.train")

    df = pd.read_parquet(DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"])

    test_df = test_split(df)

    model = joblib.load(MODEL_PATH)
    test_df["pred"] = model.predict(test_df[FEATURES])

    overall_wape = wape(test_df["Weekly_Sales"], test_df["pred"])
    print("TEST WAPE overall:", overall_wape)

    # --- WAPE by Store
    by_store = (
        test_df.groupby("Store")[["Weekly_Sales", "pred"]]
        .apply(lambda g: wape(g["Weekly_Sales"], g["pred"]))
        .reset_index(name="WAPE")
        .sort_values("WAPE")
    )
    
    by_store_path = OUT_DIR / "evaluation_wape_by_store.csv"
    by_store.to_csv(by_store_path, index=False)

    # --- WAPE by Holiday_Flag
    by_holiday = (
        test_df.groupby("Holiday_Flag")[["Weekly_Sales", "pred"]]
        .apply(lambda g: wape(g["Weekly_Sales"], g["pred"]))
        .reset_index(name="WAPE")
    )
    
    by_holiday_path = OUT_DIR / "evaluation_wape_by_holiday.csv"
    by_holiday.to_csv(by_holiday_path, index=False)

    print("✅ Saved:", by_store_path)
    print("✅ Saved:", by_holiday_path)
    print("\nTop 5 stores by lowest WAPE:")
    print(by_store.head(5).to_string(index=False))
    print("\nHoliday vs Non-holiday WAPE:")
    print(by_holiday.to_string(index=False))

if __name__ == "__main__":
    main()

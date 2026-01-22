from pathlib import Path
import json
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "train_features.parquet"

df = pd.read_parquet(DATA_PATH)

# Take 1 row as a realistic payload example
row = df.sample(1, random_state=42).iloc[0]

payload = {
    "Store": int(row["Store"]),
    "Holiday_Flag": int(row["Holiday_Flag"]),
    "Temperature": float(row["Temperature"]),
    "Fuel_Price": float(row["Fuel_Price"]),
    "CPI": float(row["CPI"]),
    "Unemployment": float(row["Unemployment"]),
    "year": int(row["year"]),
    "month": int(row["month"]),
    "weekofyear": int(row["weekofyear"]),
    "sales_lag_1": float(row["sales_lag_1"]),
    "sales_lag_2": float(row["sales_lag_2"]),
    "sales_lag_4": float(row["sales_lag_4"]),
    "sales_lag_8": float(row["sales_lag_8"]),
    "sales_roll_mean_4": float(row["sales_roll_mean_4"]),
    "sales_roll_mean_8": float(row["sales_roll_mean_8"]),
}

print(json.dumps(payload, indent=2))
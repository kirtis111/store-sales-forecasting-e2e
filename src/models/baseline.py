#Baseline (Seasonal naive using last week’s sales)

from pathlib import Path
import pandas as pd
from src.models.metrics import rmse, wape

DATA_PATH = Path("data/processed/train_features.parquet")

def time_split(df: pd.DataFrame):
    df = df.sort_values("Date").reset_index(drop=True)
    n = len(df)
    train_end = int(n * 0.8)
    valid_end = int(n * 0.9)
    return df.iloc[:train_end], df.iloc[train_end:valid_end], df.iloc[valid_end:]

def main():
    df = pd.read_parquet(DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"])

    train_df, valid_df, test_df = time_split(df)

    # Baseline: predict last week's sales (already leakage-safe because it's lag_1)
    pred_valid = valid_df["sales_lag_1"]
    pred_test = test_df["sales_lag_1"]

    print("BASELINE VALID RMSE:", rmse(valid_df["Weekly_Sales"], pred_valid))
    print("BASELINE VALID WAPE:", wape(valid_df["Weekly_Sales"], pred_valid))
    print("BASELINE TEST  RMSE:", rmse(test_df["Weekly_Sales"], pred_test))
    print("BASELINE TEST  WAPE:", wape(test_df["Weekly_Sales"], pred_test))

if __name__ == "__main__":
    main()

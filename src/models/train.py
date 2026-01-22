#Train LightGBM model
from pathlib import Path
import pandas as pd
import joblib
from lightgbm import LGBMRegressor

from src.models.metrics import rmse, wape

DATA_PATH = Path("data/processed/train_features.parquet")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Weekly_Sales"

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

    X_train, y_train = train_df[FEATURES], train_df[TARGET]
    X_valid, y_valid = valid_df[FEATURES], valid_df[TARGET]
    X_test, y_test = test_df[FEATURES], test_df[TARGET]

    model = LGBMRegressor(
        n_estimators=3000,
        learning_rate=0.03,
        num_leaves=64,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_valid, y_valid)],
        eval_metric="rmse",
    )

    pred_valid = model.predict(X_valid)
    pred_test = model.predict(X_test)

    print("LGBM VALID RMSE:", rmse(y_valid, pred_valid))
    print("LGBM VALID WAPE:", wape(y_valid, pred_valid))
    print("LGBM TEST  RMSE:", rmse(y_test, pred_test))
    print("LGBM TEST  WAPE:", wape(y_test, pred_test))

    out_path = MODEL_DIR / "lgbm_store_sales.joblib"
    joblib.dump(model, out_path)
    print("✅ Saved model:", out_path)

if __name__ == "__main__":
    main()

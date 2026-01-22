from pathlib import Path
import os
import pandas as pd

# --- Force "project root" regardless of where the script is run from
PROJECT_ROOT = Path(__file__).resolve().parents[2]   # src/features/build_features.py -> repo root
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "Walmart.csv"
OUT_DIR = PROJECT_ROOT / "data" / "processed"
OUT_PATH = OUT_DIR / "train_features.parquet"

def build_features() -> pd.DataFrame:
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Missing raw file: {RAW_PATH}")

    df = pd.read_csv(RAW_PATH)
    df["Date"] = pd.to_datetime(df["Date"].astype(str).str.strip(), dayfirst=True)
    df = df.sort_values(["Store", "Date"]).reset_index(drop=True)

    # Calendar features
    df["year"] = df["Date"].dt.year
    df["month"] = df["Date"].dt.month
    df["weekofyear"] = df["Date"].dt.isocalendar().week.astype(int)

    # Leakage-safe lags per store
    for lag in [1, 2, 4, 8]:
        df[f"sales_lag_{lag}"] = df.groupby("Store")["Weekly_Sales"].shift(lag)

    # Rolling stats (shift first to avoid using current week)
    df["sales_roll_mean_4"] = (
        df.groupby("Store")["Weekly_Sales"].shift(1).rolling(4).mean().reset_index(level=0, drop=True)
    )
    df["sales_roll_mean_8"] = (
        df.groupby("Store")["Weekly_Sales"].shift(1).rolling(8).mean().reset_index(level=0, drop=True)
    )

    # Drop early rows with NaNs from lags/rolls
    df = df.dropna().reset_index(drop=True)
    return df

if __name__ == "__main__":
    print("CWD:", os.getcwd())
    print("PROJECT_ROOT:", PROJECT_ROOT)
    print("RAW_PATH:", RAW_PATH)
    print("OUT_PATH:", OUT_PATH)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    feats = build_features()
    print("Feature DF shape:", feats.shape)

    # Write parquet (fail loudly)
    feats.to_parquet(OUT_PATH, index=False)
    print("✅ Saved:", OUT_PATH)

    # Confirm existence immediately
    print("Exists after save?", OUT_PATH.exists())

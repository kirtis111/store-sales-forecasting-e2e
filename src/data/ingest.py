from pathlib import Path
import pandas as pd

RAW_PATH = Path("data/raw/Walmart.csv")

def load_raw() -> pd.DataFrame:
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Missing file: {RAW_PATH}. Put Walmart.csv in data/raw/")
    df = pd.read_csv(RAW_PATH)
    return df

if __name__ == "__main__":
    df = load_raw()
    print("Shape:", df.shape)
    print("Columns:", list(df.columns))
    print(df.head(3))

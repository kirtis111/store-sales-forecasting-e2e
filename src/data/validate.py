from pathlib import Path
import pandas as pd

RAW_PATH = Path(r"C:\Users\kirti\VS Code Projects\VS Code\38. store-sales-forecasting-e2e\data\raw\Walmart.csv")

REQUIRED = {
    "Store", "Date", "Weekly_Sales",
    "Holiday_Flag", "Temperature",
    "Fuel_Price", "CPI", "Unemployment"
}

def validate():
    df = pd.read_csv(RAW_PATH)

    # ---- Column check
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

   # ---- Date parsing (dataset uses DD-MM-YYYY)
    df["Date_parsed"] = pd.to_datetime(
        df["Date"].astype(str).str.strip(),
        dayfirst=True,      # <--- key fix
        errors="coerce"
    )

    bad_dates = df[df["Date_parsed"].isna()]
    if not bad_dates.empty:
        print("❌ Unparseable Date values found (showing first 10):")
        print(bad_dates["Date"].head(10))
        raise ValueError(f"Date parsing failed for {len(bad_dates)} rows")

    df["Date"] = df["Date_parsed"]
    df = df.drop(columns=["Date_parsed"])

    # ---- Business constraints
    if (df["Weekly_Sales"] < 0).any():
        raise ValueError("Found negative Weekly_Sales")

    dup = df.duplicated(subset=["Store", "Date"]).sum()
    if dup > 0:
        raise ValueError(f"Found duplicate Store/Date rows: {dup}")

    print("✅ Validation passed")
    print("Date range:", df["Date"].min().date(), "→", df["Date"].max().date())
    print("Stores:", df["Store"].nunique())
    print("Rows:", len(df))

if __name__ == "__main__":
    validate()

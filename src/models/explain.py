from pathlib import Path
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# --- Paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "train_features.parquet"
MODEL_PATH = PROJECT_ROOT / "models" / "lgbm_store_sales.joblib"
OUT_DIR = PROJECT_ROOT / "docs" / "shap"
OUT_DIR.mkdir(parents=True, exist_ok=True)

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

def main():
    print("Loading data and model...")
    df = pd.read_parquet(DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"])

    model = joblib.load(MODEL_PATH)

    # --- Use a sample for speed (SHAP can be slow)
    sample_df = df.sample(n=min(1000, len(df)), random_state=42)
    X = sample_df[FEATURES]

    print("Creating SHAP explainer...")
    explainer = shap.Explainer(model, X)
    shap_values = explainer(X)

    # --- Global importance (bar)
    print("Saving global feature importance...")
    plt.figure()
    shap.plots.bar(shap_values, show=False)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "shap_global_importance.png", dpi=150)
    plt.close()

    # --- Global impact (beeswarm)
    print("Saving beeswarm plot...")
    plt.figure()
    shap.plots.beeswarm(shap_values, show=False)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "shap_beeswarm.png", dpi=150)
    plt.close()

    # --- Local explanation for 1 prediction
    print("Saving local explanation example...")
    idx = 0
    plt.figure()
    shap.plots.waterfall(shap_values[idx], show=False)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "shap_local_example.png", dpi=150)
    plt.close()

    print("✅ SHAP outputs saved to:", OUT_DIR)

if __name__ == "__main__":
    main()

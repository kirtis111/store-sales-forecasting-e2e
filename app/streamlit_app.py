from pathlib import Path
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRED_PATH = PROJECT_ROOT / "data" / "predictions" / "batch_predictions.csv"
HOLIDAY_EVAL = PROJECT_ROOT / "docs" / "evaluation_wape_by_holiday.csv"

st.set_page_config(page_title="Store Sales Forecast Demo", layout="wide")
st.title("Store Sales Forecasting (Walmart) — Demo")

if not PRED_PATH.exists():
    st.error(f"Missing predictions file: {PRED_PATH}\nRun: python -m src.inference.predict_batch")
    st.stop()

df = pd.read_csv(PRED_PATH)
df["Date"] = pd.to_datetime(df["Date"])

# Sidebar filters
stores = sorted(df["Store"].unique())
store = st.sidebar.selectbox("Select Store", stores)

view = df[df["Store"] == store].sort_values("Date")

# KPI row
col1, col2, col3 = st.columns(3)
col1.metric("Rows (selected store)", len(view))
col2.metric("Start date", str(view["Date"].min().date()))
col3.metric("End date", str(view["Date"].max().date()))

st.subheader(f"Actual vs Predicted — Store {store}")
chart_df = view[["Date", "Weekly_Sales", "pred_weekly_sales"]].set_index("Date")
st.line_chart(chart_df)

st.subheader("Prediction Table (latest 20)")
st.dataframe(view.sort_values("Date", ascending=False).head(20), width="stretch")

# Holiday slice metrics (if exists)
st.subheader("Error Slice: Holiday vs Non-Holiday (WAPE)")
if HOLIDAY_EVAL.exists():
    holiday_df = pd.read_csv(HOLIDAY_EVAL)
    st.dataframe(holiday_df, width="stretch")
else:
    st.info("Run: python -m src.models.evaluate to generate holiday WAPE report.")

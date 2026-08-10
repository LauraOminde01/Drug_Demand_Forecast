"""
Step 15: A Streamlit dashboard that shows predicted demand and reorder
recommendations for all 8 drug categories.

Run with: streamlit run src/app.py
"""

import os
import streamlit as st
import pandas as pd
from xgboost import XGBRegressor

st.set_page_config(page_title="Clinic Drug Demand Forecast", layout="wide")

# Using the script's own location instead of a plain relative path -
# "salesdaily.csv" only works if you happen to launch streamlit from
# exactly the right folder. This version works no matter where you
# run the command from.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "salesdaily.csv")

DRUG_CATEGORIES = ["M01AB", "M01AE", "N02BA", "N02BE", "N05B", "N05C", "R03", "R06"]
feature_cols = ["lag_1", "lag_7", "lag_14", "rolling_mean_7",
                 "rolling_std_7", "day_of_week", "month"]

BEST_MODEL = {
    "M01AB": "baseline", "M01AE": "xgboost", "N02BA": "xgboost",
    "N02BE": "xgboost", "N05B": "xgboost", "N05C": "xgboost",
    "R03": "baseline", "R06": "xgboost",
}


# @st.cache_data means this function's result gets stored after the
# first run - Streamlit re-runs your whole script on every user
# interaction (like moving a slider), so without caching we'd reload
# and reprocess the CSV every single time someone touches the page,
# which would feel slow.
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    # The dates in this file are month/day/year (e.g. "1/13/2014" =
    # Jan 13th), not day/month/year like we originally assumed.
    # Specifying the exact format is safer than dayfirst=True/False,
    # since it fails loudly on anything unexpected instead of silently
    # misreading ambiguous dates (e.g. "3/4/2014" - is that March 4th
    # or April 3rd? dayfirst guessing can get this wrong with no error).
    df["datum"] = pd.to_datetime(df["datum"], format="%m/%d/%Y")
    return df.sort_values("datum").reset_index(drop=True)


def get_prediction_for_category(df: pd.DataFrame, category: str) -> float:
    data = df[["datum", category]].copy()
    for lag in [1, 7, 14]:
        data[f"lag_{lag}"] = data[category].shift(lag)
    data["rolling_mean_7"] = data[category].shift(1).rolling(7).mean()
    data["rolling_std_7"] = data[category].shift(1).rolling(7).std()
    data["day_of_week"] = data["datum"].dt.dayofweek
    data["month"] = data["datum"].dt.month
    data = data.dropna().reset_index(drop=True)

    if BEST_MODEL[category] == "baseline":
        return float(data[category].tail(7).mean())

    model = XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42)
    model.fit(data[feature_cols], data[category])
    return float(model.predict(data[feature_cols].iloc[[-1]])[0])


st.title("Clinic Drug Demand Forecast & Reorder Dashboard")
st.caption("Predicted daily demand per drug category, with reorder alerts based on current stock.")

df = load_data()

# st.sidebar puts these controls in a left-hand panel instead of the
# main page - keeps the settings separate from the results.
st.sidebar.header("Current Stock Levels")
safety_days = st.sidebar.slider("Safety stock threshold (days)", 1, 14, 7)

stock_levels = {}
for category in DRUG_CATEGORIES:
    # number_input creates an editable field - the user can type in
    # their actual stock numbers instead of us hardcoding examples.
    stock_levels[category] = st.sidebar.number_input(
        f"{category} stock (units)", min_value=0, value=20, key=category
    )

rows = []
for category in DRUG_CATEGORIES:
    predicted = get_prediction_for_category(df, category)
    days_left = stock_levels[category] / predicted if predicted > 0 else float("inf")
    rows.append({
        "Category": category,
        "Model used": BEST_MODEL[category],
        "Predicted daily demand": round(predicted, 1),
        "Current stock": stock_levels[category],
        "Days of stock left": round(days_left, 1),
        "Reorder needed": "Yes" if days_left < safety_days else "No",
    })

results_df = pd.DataFrame(rows)

# Highlight rows that need reordering in red, so it's visually obvious
# at a glance rather than requiring the user to read every row.
def highlight_reorder(row):
    color = "background-color: #ffcccc" if row["Reorder needed"] == "Yes" else ""
    return [color] * len(row)

st.dataframe(results_df.style.apply(highlight_reorder, axis=1), use_container_width=True)

st.subheader("Historical trend")
selected_category = st.selectbox("View trend for:", DRUG_CATEGORIES)
st.line_chart(df.set_index("datum")[selected_category])
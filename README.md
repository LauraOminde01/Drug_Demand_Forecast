# Clinic Drug Demand Forecasting & Reorder System

A time-series forecasting project that predicts daily drug demand across 8 pharmaceutical categories and translates those predictions into actionable restock recommendations for a clinic/pharmacy setting.

## Overview

Managing drug inventory is a real supply-chain problem: order too little and patients go without medication; order too much and stock expires or ties up capital. This project builds a forecasting pipeline that predicts near-term demand per drug category, then uses those predictions to flag when stock is running low.

## Dataset

[Pharma Sales Data](https://www.kaggle.com/datasets/milanzdravkovic/pharma-sales-data) (Kaggle) - six years (2014–2019) of daily sales across 8 ATC (Anatomical Therapeutic Chemical) drug categories:

| Code | Category |
|------|----------|
| M01AB | Anti-inflammatory/antirheumatic (non-steroidal) |
| M01AE | Anti-inflammatory/antirheumatic (propionic acid derivatives) |
| N02BA | Analgesics (salicylic acid derivatives) |
| N02BE | Analgesics (pyrazolones/anilides) |
| N05B | Anxiolytics |
| N05C | Hypnotics/sedatives |
| R03 | Drugs for obstructive airway disease (respiratory) |
| R06 | Antihistamines |

This dataset has also been used in published forecasting research comparing ARIMA, LSTM, and XGBoost approaches, which gives this project a citable benchmark.

## Methodology

1. **EDA** - checked data completeness, visualized per-category trends, and confirmed weekly seasonality via both a weekday-average groupby and formal seasonal decomposition.
2. **Baseline** - a naive 7-day moving average, used as the minimum bar any real model needs to clear.
3. **SARIMA** - a seasonal statistical model (weekly seasonal period), tested at multiple forecast horizons.
4. **XGBoost** - gradient-boosted trees using engineered lag (1/7/14-day), rolling mean/std, and calendar (weekday, month) features.
5. **Per-category model selection** - rather than forcing one model on every category, the better-performing model (by MAE) was selected per category.
6. **Reorder logic** - predicted daily demand is compared against current stock to flag categories needing restock within a configurable safety-stock window.

## Honest findings

- SARIMA did **not** consistently beat the naive baseline at any tested horizon (7/14/30/90 days) for the R03 category — a genuine result worth noting rather than a modeling failure.
- XGBoost beat the baseline in **6 of 8 categories**, with the largest improvement on N02BE. It underperformed the baseline on M01AB and R03, which are kept in as an honest limitation rather than cherry-picked away.
- **Known data-quality note:** the dataset's date format is month/day/year, not day/month/year as initially assumed. This was caught via a parsing error and corrected (`format="%m/%d/%Y"`); any calendar-derived features computed before the fix should be treated as provisional pending a re-run with the corrected date parsing.

## Dashboard

A Streamlit dashboard (`app.py`) displays:
- Predicted daily demand and reorder status per category, with low-stock rows highlighted
- An adjustable safety-stock threshold slider
- Editable current-stock inputs per category
- A historical trend chart with category selection

## Tech stack

Python, pandas, statsmodels (SARIMA), XGBoost, scikit-learn, Streamlit, matplotlib

## Limitations & next steps

- Reorder logic is simplified (no supplier lead time or order-cost modeling)
- Forecasts are per-category, not per-SKU
- Date-parsing fix should be propagated through the full pipeline and results re-validated
- Could be extended with yearly seasonality (flu season effects) alongside the current weekly seasonality

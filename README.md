# AI-Powered Sales Forecasting Dashboard (Task 1)

## Overview
This project implements a **sales forecasting dashboard** using historical retail data. The goal is to predict future sales trends, visualize seasonality and residuals, and provide data ready for Power BI integration.

The solution uses both **Prophet** (for time series forecasting) and **Random Forest Regression** (as a fallback), generating accurate forecasts and comprehensive visualizations.

---

## Dataset
- Source: Sample retail sales dataset
- File: `Sample - Superstore.csv`
- Frequency: Daily sales data aggregated to **monthly** totals
- Key Columns:
  - `Order Date`: Date of sale
  - `Sales`: Sales amount

---

## Features
- **Time Series Forecasting:** Using Prophet for trend and seasonality modeling.
- **Regression-Based Forecasting:** Using Random Forest with lag features and rolling averages.
- **Visualization:** Matplotlib plots for forecasts, residuals, and monthly seasonality.
- **Power BI Ready:** CSV outputs ready to use in dashboards.

---

## Folder Structure
future interns/
│
├── ft1.py # Main Python script for forecasting
├── Sample - Superstore.csv # Dataset
├── forecast_outputs/ # Generated outputs
│ ├── forecast_rf.png # Forecast plot (Random Forest)
│ ├── seasonality_by_month.png
│ ├── residuals_rf.png
│ ├── forecast_table.csv # Holdout + future forecast
│ ├── powerbi_ready.csv # Series + predictions for Power BI
│ └── ... # Other plots if using Prophet
└── README.md # Project documentation


---

## How to Run
1. **Install dependencies:**
```bash
pip install pandas numpy matplotlib scikit-learn prophet

## Run the script
python ft1.py

##Outputs:
Forecast plots and CSV files will be saved in forecast_outputs/.
Plots will also display automatically when running the script.

##Skills Gained:
Time Series Forecasting (Prophet)
Regression-based Forecasting (Random Forest)
Data Visualization (Matplotlib)
Data Preparation for BI Tools (Power BI)

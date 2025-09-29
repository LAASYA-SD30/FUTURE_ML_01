#  TASK 1 : AI-POWERED SALES FORECASTING DASHBOARD
import warnings, os
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

DATA_PATH = r"C:\Users\laasy\OneDrive\Desktop\future interns\Sample - Superstore.csv"
OUT_DIR = r"C:\Users\laasy\OneDrive\Desktop\future interns\forecast_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# --- LOAD & AGGREGATE (monthly) ---
df = pd.read_csv(DATA_PATH, encoding="latin-1")
df['Order Date'] = pd.to_datetime(df['Order Date'], errors='coerce')
df = df.dropna(subset=['Order Date'])
monthly = df.groupby(pd.Grouper(key='Order Date', freq='M'))['Sales'].sum().reset_index()
monthly.rename(columns={'Order Date':'ds','Sales':'y'}, inplace=True)
monthly = monthly.sort_values('ds').reset_index(drop=True)

# Holdout: last 6 periods (or fewer if small data)
H = min(6, max(1, int(len(monthly)*0.2)))
train = monthly[:-H].copy().reset_index(drop=True)
test = monthly[-H:].copy().reset_index(drop=True)

def rmse(a,b): return float(np.sqrt(mean_squared_error(a,b)))

# --- TRY PROPHET FIRST ---
use_prophet = False
try:
    from prophet import Prophet
    use_prophet = True
except Exception:
    try:
        from fbprophet import Prophet
        use_prophet = True
    except Exception:
        use_prophet = False

if use_prophet:
    # Fit Prophet
    m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False, interval_width=0.9)
    m.fit(train.rename(columns={'ds':'ds','y':'y'}))
    future = m.make_future_dataframe(periods=H + 12, freq='MS')      # holdout + 12-month forecast
    fcst = m.predict(future)
    
    # prepare predictions
    pred = fcst[['ds','yhat','yhat_lower','yhat_upper']].rename(columns={'yhat':'y_pred','yhat_lower':'y_lower','yhat_upper':'y_upper'})
    hold_pred = pred[pred['ds'].isin(test['ds'])][['ds','y_pred']].reset_index(drop=True)
    future_pred = pred[~pred['ds'].isin(monthly['ds'])].head(12).reset_index(drop=True)

    # eval
    merged = test.merge(hold_pred, on='ds', how='left')
    mae_val = mean_absolute_error(merged['y'], merged['y_pred'])
    rmse_val = rmse(merged['y'], merged['y_pred'])
    print(f"Model: Prophet | Holdout MAE: {mae_val:.2f} | RMSE: {rmse_val:.2f}")

    # plots: forecast + components
    fig1 = m.plot(fcst)
    fig1.suptitle("Forecast (Prophet)")
    fig1.savefig(os.path.join(OUT_DIR,"forecast_prophet.png"), bbox_inches='tight')
    plt.show()  # display immediately

    try:
        fig2 = m.plot_components(fcst)
        fig2.savefig(os.path.join(OUT_DIR,"components_prophet.png"), bbox_inches='tight')
        plt.show()  # display immediately
    except Exception:
        pass

    # save CSVs
    pd.concat([merged[['ds','y','y_pred']], future_pred[['ds','y_pred']]], ignore_index=True).to_csv(
        os.path.join(OUT_DIR,"forecast_table.csv"), index=False
    )
    # powerbi ready: full series with available predictions
    powerbi = monthly.set_index('ds').join(pred.set_index('ds')['y_pred']).reset_index()
    powerbi.to_csv(os.path.join(OUT_DIR,"powerbi_ready.csv"), index=False)

else:
    # --- RandomForest fallback ---
    data = monthly.copy()
    data['t'] = np.arange(len(data))
    data['month'] = data['ds'].dt.month
    for lag in [1,2,3,6,12]:
        data[f'lag_{lag}'] = data['y'].shift(lag)
    data['rolling_3'] = data['y'].rolling(3, min_periods=1).mean().shift(1)
    data = data.dropna().reset_index(drop=True)

    # split consistent with earlier H
    train_ds = monthly['ds'][:-H].tolist()
    train_data = data[data['ds'].isin(train_ds)].copy()
    test_data = data[~data['ds'].isin(train_ds)].copy()

    FEATURES = ['t','month','lag_1','lag_2','lag_3','lag_6','lag_12','rolling_3']
    for f in FEATURES:
        if f not in train_data.columns: train_data[f]=0; test_data[f]=0

    rf = RandomForestRegressor(n_estimators=200, random_state=42)
    rf.fit(train_data[FEATURES], train_data['y'])

    test_data = test_data.copy()
    test_data.loc[:, 'y_pred'] = rf.predict(test_data[FEATURES])
    merged = test_data[['ds','y','y_pred']].reset_index(drop=True)
    mae_val = mean_absolute_error(merged['y'], merged['y_pred'])
    rmse_val = rmse(merged['y'], merged['y_pred'])
    print(f"Model: RandomForest | Holdout MAE: {mae_val:.2f} | RMSE: {rmse_val:.2f}")

    # recursive future forecast 12 months
    last_ds = monthly['ds'].max()
    future_dates = [last_ds + pd.DateOffset(months=i) for i in range(1,13)]
    series = monthly.set_index('ds')['y'].copy()
    fut_preds = []
    for fut_ds in future_dates:
        t = len(series)
        month = fut_ds.month
        def get_lag(l):
            return series.iloc[-l] if len(series)>=l else series.iloc[-1]
        lag_vals = {f'lag_{l}': get_lag(l) for l in [1,2,3,6,12]}
        rolling_3 = series.rolling(3, min_periods=1).mean().iloc[-1]
        feat = pd.DataFrame([{
            't': t, 'month': month,
            'lag_1': lag_vals['lag_1'], 'lag_2': lag_vals['lag_2'], 'lag_3': lag_vals['lag_3'],
            'lag_6': lag_vals['lag_6'], 'lag_12': lag_vals['lag_12'], 'rolling_3': rolling_3
        }])[FEATURES]
        pred = rf.predict(feat)[0]
        fut_preds.append({'ds': fut_ds, 'y_pred': float(pred)})
        series.loc[fut_ds] = pred

    future_pred = pd.DataFrame(fut_preds)

    # plots: historical + holdout preds + future preds
    plt.figure(figsize=(10,5))
    plt.plot(monthly['ds'], monthly['y'], label='Historical')
    plt.plot(merged['ds'], merged['y_pred'], '--', label='Holdout Prediction')
    plt.plot(future_pred['ds'], future_pred['y_pred'], '--', label='12-month Forecast')
    plt.title('Sales Forecast (RandomForest)')
    plt.xlabel('Date'); plt.ylabel('Sales'); plt.legend(); plt.grid(True)
    plt.savefig(os.path.join(OUT_DIR,"forecast_rf.png"), bbox_inches='tight')
    plt.show()  # display immediately

    # seasonality by month
    monthly['month'] = monthly['ds'].dt.month
    season = monthly.groupby('month', as_index=False)['y'].mean().sort_values('month')
    plt.figure(figsize=(7,4))
    plt.plot(season['month'], season['y'], marker='o')
    plt.title('Average Sales by Month'); plt.xlabel('Month'); plt.ylabel('Avg Sales'); plt.grid(True)
    plt.savefig(os.path.join(OUT_DIR,"seasonality_by_month.png"), bbox_inches='tight')
    plt.show()

    # residuals
    residuals = merged.copy(); residuals['resid']=residuals['y']-residuals['y_pred']
    plt.figure(figsize=(7,3))
    plt.axhline(0, linestyle='--', color='gray')
    plt.plot(residuals['ds'], residuals['resid'], marker='o')
    plt.title('Holdout Residuals')
    plt.savefig(os.path.join(OUT_DIR,"residuals_rf.png"), bbox_inches='tight')
    plt.show()

    # save CSVs
    pd.concat([merged[['ds','y','y_pred']], future_pred[['ds','y_pred']]], ignore_index=True).to_csv(
        os.path.join(OUT_DIR,"forecast_table.csv"), index=False
    )
    powerbi = monthly.set_index('ds').join(pd.concat([merged[['ds','y_pred']].set_index('ds'), future_pred.set_index('ds')['y_pred']], axis=0)).reset_index()
    powerbi.to_csv(os.path.join(OUT_DIR,"powerbi_ready.csv"), index=False)

# Final short message
print("Done. Files saved to:", OUT_DIR)
print("- forecast_table.csv  (holdout + future forecast)")
print("- powerbi_ready.csv   (series + predictions for Power BI)")
print("- PNG visuals saved and displayed (forecast + seasonality + residuals or Prophet components)")

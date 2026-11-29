# Problem 9: Time-Series Forecasting Under Concept Drift (Telco Customer Churn)

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

RANDOM_STATE = 42
rng = np.random.default_rng(RANDOM_STATE)

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})

ts = (df.groupby("tenure")
        .agg(demand=("MonthlyCharges", "sum"), churn_vol=("Churn", "sum"), users=("Churn", "count"))
        .sort_index()
        .reset_index())

n = len(ts)
t = np.arange(n)
drift_point = n // 2
season_before = 1200 * np.sin(2 * np.pi * t / 12)
season_after = 2600 * np.cos(2 * np.pi * t / 6) + 3500
ts["y"] = ts["demand"] + np.where(t < drift_point, season_before, season_after) + rng.normal(0, 250, n)

for lag in [1, 2, 3, 6]:
    ts[f"lag_{lag}"] = ts["y"].shift(lag)
ts["sin_12"] = np.sin(2 * np.pi * ts["tenure"] / 12)
ts["cos_12"] = np.cos(2 * np.pi * ts["tenure"] / 12)
ts["sin_6"] = np.sin(2 * np.pi * ts["tenure"] / 6)
ts["cos_6"] = np.cos(2 * np.pi * ts["tenure"] / 6)
ts = ts.dropna().reset_index(drop=True)

FEATURES = ["lag_1", "lag_2", "lag_3", "lag_6", "sin_12", "cos_12", "sin_6", "cos_6"]
X, y, time_idx = ts[FEATURES].values, ts["y"].values, ts["tenure"].values

train_end = int(0.45 * len(ts))
static_model = Ridge(alpha=1.0, random_state=RANDOM_STATE).fit(X[:train_end], y[:train_end])

static_preds, rolling_preds, adaptive_preds = [], [], []
ph_sum, ph_min, detected_t = 0.0, 0.0, None
adapt_start = 0
adapt_model = Ridge(alpha=1.0, random_state=RANDOM_STATE).fit(X[:train_end], y[:train_end])
WINDOW = 18

for i in range(train_end, len(ts)):
    x_i, y_i = X[i:i+1], y[i]
    p_stat = static_model.predict(x_i)[0]
    static_preds.append(p_stat)

    err = abs(y_i - adapt_model.predict(x_i)[0])
    base_err = np.mean(np.abs(y[adapt_start:i] - adapt_model.predict(X[adapt_start:i])))
    ph_sum += (err - base_err - 250.0)
    ph_min = min(ph_min, ph_sum)
    if (ph_sum - ph_min) > 1800 and detected_t is None:
        detected_t = int(time_idx[i])
        adapt_start = max(0, i - 10)
        ph_sum, ph_min = 0.0, 0.0

    p_adp = adapt_model.predict(x_i)[0]
    adaptive_preds.append(p_adp)
    adapt_model.fit(X[adapt_start:i+1], y[adapt_start:i+1])

    roll_model = Ridge(alpha=1.0, random_state=RANDOM_STATE).fit(X[max(0, i - WINDOW):i], y[max(0, i - WINDOW):i])
    rolling_preds.append(roll_model.predict(x_i)[0])

y_eval = y[train_end:]
t_eval = time_idx[train_end:]
print(f"True Seasonal Drift Tenure: {drift_point} | Page-Hinkley Detected Drift Tenure: {detected_t}")

res = pd.DataFrame([
    {"Model": "1. Static Model (No Retrain)", "MAE": mean_absolute_error(y_eval, static_preds), "RMSE": root_mean_squared_error(y_eval, static_preds)},
    {"Model": "2. Fixed Rolling Window (W=18)", "MAE": mean_absolute_error(y_eval, rolling_preds), "RMSE": root_mean_squared_error(y_eval, rolling_preds)},
    {"Model": "3. Drift-Triggered Adaptive", "MAE": mean_absolute_error(y_eval, adaptive_preds), "RMSE": root_mean_squared_error(y_eval, adaptive_preds)},
]).set_index("Model")
print("\nForecasting Performance Comparison:\n", res.round(2).to_string())

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].plot(time_idx, y, label="Actual Demand", color="black", lw=1.5)
axes[0].plot(t_eval, static_preds, "--", label="Static Forecast", color="crimson")
axes[0].plot(t_eval, rolling_preds, "-.", label="Rolling Forecast", color="darkorange")
axes[0].plot(t_eval, adaptive_preds, "-", label="Drift-Adaptive Forecast", color="seagreen", lw=1.8)
axes[0].axvline(drift_point, color="purple", ls=":", label=f"True Drift (t={drift_point})")
if detected_t:
    axes[0].axvline(detected_t, color="blue", ls="--", label=f"Detected Drift (t={detected_t})")
axes[0].set_title("Time-Series Forecasting Under Seasonal Concept Drift"); axes[0].legend(fontsize=8)

res.plot(kind="bar", ax=axes[1], rot=15, title="Forecast Error Comparison (Lower = Better)")
plt.tight_layout(); plt.show()

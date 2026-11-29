# Problem 8: Anomaly Detection with No Labels (Telco Customer Churn)

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.decomposition import PCA

RANDOM_STATE = 42
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv").drop(columns=["customerID"])
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
churn_proxy = df["Churn"].map({"No": 0, "Yes": 1}).values

FEATURES = [c for c in df.columns if c != "Churn"]
NUM_COLS = df[FEATURES].select_dtypes(include=np.number).columns.tolist()
CAT_COLS = [c for c in FEATURES if c not in NUM_COLS]

prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_COLS),
    ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False), CAT_COLS),
], sparse_threshold=0.0)
X = prep.fit_transform(df[FEATURES])

CONTAM = 0.05
iso = IsolationForest(n_estimators=200, contamination=CONTAM, random_state=RANDOM_STATE, n_jobs=-1)
lof = LocalOutlierFactor(n_neighbors=25, contamination=CONTAM, n_jobs=-1)

anom_iso = (iso.fit_predict(X) == -1).astype(int)
anom_lof = (lof.fit_predict(X) == -1).astype(int)
anom_both = (anom_iso & anom_lof).astype(int)

inter = int(anom_both.sum())
union = int((anom_iso | anom_lof).sum())
jaccard = inter / max(union, 1)
print(f"Flagged Anomalies -> IsolationForest: {anom_iso.sum()} | LOF: {anom_lof.sum()} | Both (Overlap): {inter}")
print(f"Overlap Jaccard Similarity: {jaccard:.4f} | Agreement Rate: {(anom_iso == anom_lof).mean():.4f}")

df["billing_mismatch"] = np.abs(df["TotalCharges"] - df["tenure"] * df["MonthlyCharges"])
df["zero_tenure_flag"] = (df["tenure"] == 0).astype(int)
df["extreme_charges"] = (df["MonthlyCharges"] > df["MonthlyCharges"].quantile(0.95)).astype(int)
df["churn_proxy"] = churn_proxy

groups = {
    "Normal (Neither)": (anom_iso == 0) & (anom_lof == 0),
    "IsolationForest Only": (anom_iso == 1) & (anom_lof == 0),
    "LOF Only": (anom_iso == 0) & (anom_lof == 1),
    "Consensus Anomalies (Both)": anom_both == 1,
}

proxy_rows = []
for name, mask in groups.items():
    sub = df[mask]
    proxy_rows.append({
        "Segment": name,
        "Count": len(sub),
        "Avg_Billing_Mismatch": sub["billing_mismatch"].mean(),
        "Zero_Tenure_%": sub["zero_tenure_flag"].mean() * 100,
        "Extreme_Charges_%": sub["extreme_charges"].mean() * 100,
        "Proxy_Churn_Rate_%": sub["churn_proxy"].mean() * 100,
    })

val_df = pd.DataFrame(proxy_rows).set_index("Segment")
print("\nProxy Metric Validation (Normal vs Detected Anomalies):\n", val_df.round(2).to_string())

X_2d = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(X)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].scatter(X_2d[anom_both == 0, 0], X_2d[anom_both == 0, 1], s=8, alpha=0.3, label="Normal", color="steelblue")
axes[0].scatter(X_2d[anom_iso == 1, 0], X_2d[anom_iso == 1, 1], s=18, alpha=0.7, label="IsoForest", color="orange")
axes[0].scatter(X_2d[anom_both == 1, 0], X_2d[anom_both == 1, 1], s=28, alpha=0.9, label="Both (Consensus)", color="crimson")
axes[0].set_title("PCA Projection of Detected Anomalies"); axes[0].legend()

val_df[["Zero_Tenure_%", "Extreme_Charges_%", "Proxy_Churn_Rate_%"]].plot(kind="bar", ax=axes[1], rot=20, title="Proxy Validation Across Segments")
plt.tight_layout(); plt.show()

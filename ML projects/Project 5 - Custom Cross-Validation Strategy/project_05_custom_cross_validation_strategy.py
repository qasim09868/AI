# Problem 5: Custom Cross-Validation Strategy (Telco Customer Churn)

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, f1_score

RANDOM_STATE = 42
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv").drop(columns=["customerID"])
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})

df["cohort_time"] = pd.Timestamp("2020-01-01") - pd.to_timedelta(df["tenure"] * 30.44, unit="D")
df = df.sort_values("cohort_time").reset_index(drop=True)
df["account_group"] = (
    df["Contract"].astype(str) + "_" +
    df["PaymentMethod"].astype(str) + "_" +
    pd.qcut(df["MonthlyCharges"], q=25, labels=False, duplicates="drop").astype(str)
)

y = df["Churn"].values
FEATURES = [c for c in df.columns if c not in ("Churn", "cohort_time", "account_group")]
NUM_COLS = df[FEATURES].select_dtypes(include=np.number).columns.tolist()
CAT_COLS = [c for c in FEATURES if c not in NUM_COLS]

def make_pipe(model):
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False), CAT_COLS),
    ], sparse_threshold=0.0)
    return Pipeline([("prep", prep), ("clf", model)])

class GroupedTimeSeriesSplit:
    def __init__(self, n_splits=5, gap_days=30):
        self.n_splits = n_splits
        self.gap_days = pd.Timedelta(days=gap_days)

    def split(self, X, y=None, groups=None, times=None):
        order = np.argsort(times.values, kind="stable")
        chunks = np.array_split(order, self.n_splits + 1)
        for i in range(1, self.n_splits + 1):
            val_idx = chunks[i]
            val_start = times.iloc[val_idx].min()
            val_groups = set(groups.iloc[val_idx])
            tr_cand = np.concatenate(chunks[:i])
            time_ok = times.iloc[tr_cand] < (val_start - self.gap_days)
            grp_ok = ~groups.iloc[tr_cand].isin(val_groups)
            tr_idx = tr_cand[(time_ok & grp_ok).values]
            if len(tr_idx) > 0 and len(val_idx) > 0:
                yield tr_idx, val_idx

def audit_cv(name, splits, times, groups):
    rows = []
    for f, (tr, va) in enumerate(splits, 1):
        time_leak = (times.iloc[tr].values[:, None] >= times.iloc[va].values[None, :]).any(axis=0).mean()
        grp_leak = len(set(groups.iloc[tr]) & set(groups.iloc[va])) / max(len(set(groups.iloc[va])), 1)
        for mname, clf in [("LogReg", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
                           ("RandForest", RandomForestClassifier(n_estimators=150, random_state=RANDOM_STATE, n_jobs=-1))]:
            p = make_pipe(clf).fit(df.iloc[tr][FEATURES], y[tr]).predict_proba(df.iloc[va][FEATURES])[:, 1]
            rows.append({"strategy": name, "fold": f, "model": mname, "auc": roc_auc_score(y[va], p),
                         "f1": f1_score(y[va], p >= 0.5), "temporal_leak_%": time_leak * 100, "group_overlap_%": grp_leak * 100})
    return pd.DataFrame(rows)

kf_splits = list(KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE).split(df))
skf_splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE).split(df, y))
custom_splits = list(GroupedTimeSeriesSplit(n_splits=5, gap_days=30).split(df, y, groups=df["account_group"], times=df["cohort_time"]))

res = pd.concat([
    audit_cv("1. Standard KFold (Invalid)", kf_splits, df["cohort_time"], df["account_group"]),
    audit_cv("2. Stratified KFold (Invalid)", skf_splits, df["cohort_time"], df["account_group"]),
    audit_cv("3. Custom Grouped-Time CV (Valid)", custom_splits, df["cohort_time"], df["account_group"]),
])

summary = res.groupby(["strategy", "model"])[["auc", "f1", "temporal_leak_%", "group_overlap_%"]].mean().round(4)
print("CV Comparison (Why Standard K-Fold is Invalid):\n", summary.to_string())

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
summary["auc"].unstack().plot(kind="bar", ax=axes[0], rot=15, title="Mean ROC-AUC: Inflated vs Valid CV")
axes[0].set_ylim(0.5, 0.95)
summary.xs("LogReg", level="model")[["temporal_leak_%", "group_overlap_%"]].plot(kind="bar", ax=axes[1], rot=15, title="Data Leakage Violations (%)")
plt.tight_layout(); plt.show()

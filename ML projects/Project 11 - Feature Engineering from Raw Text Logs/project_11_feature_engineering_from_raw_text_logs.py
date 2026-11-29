# Problem 11: Feature Engineering from Raw Text Logs (Telco Customer Churn)

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

RANDOM_STATE = 42
rng = np.random.default_rng(RANDOM_STATE)

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})

logs = []
for _, r in df.iterrows():
    lvl = "ERROR" if (r["Churn"] == 1 and rng.random() < 0.65) or (r["Churn"] == 0 and rng.random() < 0.15) else ("WARN" if rng.random() < 0.35 else "INFO")
    ev = ("timeout_disconnect billing_dispute cancel_inquiry" if lvl == "ERROR" else
          ("packet_loss latency_spike payment_retry" if lvl == "WARN" else "session_ok auto_renew_active"))
    lat = int(rng.integers(250, 950)) if lvl == "ERROR" else int(rng.integers(20, 180))
    logs.append(f"[2026-01-15] cid={r['customerID']} level={lvl} svc={r['InternetService'].replace(' ', '_')} plan={r['Contract'].replace(' ', '_')} latency={lat}ms msg={ev}")

df["raw_log"] = logs
df.drop(columns=["customerID"], inplace=True)

df["log_err_cnt"] = df["raw_log"].str.count("level=ERROR")
df["log_warn_cnt"] = df["raw_log"].str.count("level=WARN")
df["log_latency_ms"] = df["raw_log"].str.extract(r"latency=(\d+)ms").astype(float)
df["log_dispute_flag"] = df["raw_log"].str.contains("dispute|cancel").astype(int)

y = df["Churn"].values
TAB_COLS = [c for c in df.columns if c not in ("Churn", "raw_log", "log_err_cnt", "log_warn_cnt", "log_latency_ms", "log_dispute_flag")]
LOG_NUM_COLS = ["log_err_cnt", "log_warn_cnt", "log_latency_ms", "log_dispute_flag"]
NUM_COLS = df[TAB_COLS].select_dtypes(include=np.number).columns.tolist()
CAT_COLS = [c for c in TAB_COLS if c not in NUM_COLS]

X_tr, X_te, y_tr, y_te = train_test_split(df.drop(columns=["Churn"]), y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

prep_tab = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_COLS),
    ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False), CAT_COLS),
], sparse_threshold=0.0)

prep_full = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_COLS + LOG_NUM_COLS),
    ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False), CAT_COLS),
    ("tfidf_svd", Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=300)),
        ("svd", TruncatedSVD(n_components=8, random_state=RANDOM_STATE)),
        ("sc", StandardScaler()),
    ]), "raw_log"),
], sparse_threshold=0.0)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
rows = []
for feat_set, prep in [("1. Tabular Only (Baseline)", prep_tab), ("2. Tabular + Structured & SVD Log Features", prep_full)]:
    for mname, clf in [("LogReg", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
                       ("RandForest", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1))]:
        pipe = Pipeline([("prep", prep), ("clf", clf)])
        cv_auc = cross_val_score(pipe, X_tr, y_tr, cv=skf, scoring="roc_auc").mean()
        p = pipe.fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
        rows.append({
            "Feature_Set": feat_set, "Model": mname,
            "CV_AUC": cv_auc, "Test_AUC": roc_auc_score(y_te, p),
            "Test_PR_AUC": average_precision_score(y_te, p), "Test_F1": f1_score(y_te, p >= 0.5)
        })

res = pd.DataFrame(rows)
print("Sample Raw Log:\n", df["raw_log"].iloc[0])
print("\nContribution of Text-Derived Log Features:\n", res.set_index(["Feature_Set", "Model"]).round(4).to_string())

svd_step = prep_full.fit(X_tr).named_transformers_["tfidf_svd"].named_steps["svd"]
print(f"\nSVD Explained Variance (8 components from TF-IDF): {svd_step.explained_variance_ratio_.sum():.2%}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
res.pivot(index="Feature_Set", columns="Model", values="Test_AUC").plot(kind="bar", ax=axes[0], rot=12, title="Test ROC-AUC: Tabular vs +Text Logs")
axes[0].set_ylim(0.70, 0.98)
res.pivot(index="Feature_Set", columns="Model", values="Test_PR_AUC").plot(kind="bar", ax=axes[1], rot=12, title="Test PR-AUC: Tabular vs +Text Logs")
axes[1].set_ylim(0.50, 0.98)
plt.tight_layout(); plt.show()

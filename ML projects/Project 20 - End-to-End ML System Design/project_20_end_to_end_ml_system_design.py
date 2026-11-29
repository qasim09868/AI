# Problem 20: End-to-End ML System Design (Telco Customer Churn)

import warnings
warnings.filterwarnings("ignore")

import os
import json
import hashlib
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

RANDOM_STATE = 42
ARTIFACT_DIR = "artifacts_telco"
os.makedirs(ARTIFACT_DIR, exist_ok=True)
CONFIG = {"margin": 0.5, "lifetime_months": 12, "offer_cost": 50.0, "offer_success": 0.30, "capacity_frac": 0.10}

raw = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
CAT_COLS = ["gender", "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod"]
NUM_COLS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
RAW_FEATS = CAT_COLS + NUM_COLS

def validate_batch(df):
    errs = []
    if (df["tenure"] < 0).any(): errs.append("Negative tenure")
    if pd.to_numeric(df["TotalCharges"], errors="coerce").isna().mul(df["tenure"] != 0).any(): errs.append("Invalid TotalCharges")
    if df["customerID"].duplicated().any(): errs.append("Duplicate customerID")
    return errs

b = raw["customerID"].map(lambda cid: int(hashlib.md5(str(cid).encode()).hexdigest(), 16) % 100)
train, val, test = (raw[np.where(b < 60, "train", np.where(b < 80, "val", "test")) == s].reset_index(drop=True) for s in ["train", "val", "test"])
y_tr, y_va, y_te = ((d["Churn"] == "Yes").astype(int).values for d in (train, val, test))

class TelcoFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        cd = pd.to_numeric(X["TotalCharges"], errors="coerce").fillna(0.0) - X["tenure"] * X["MonthlyCharges"]
        self.lo_, self.hi_ = float(cd.quantile(0.01)), float(cd.quantile(0.99))
        return self
    def transform(self, X):
        o = X[RAW_FEATS].copy()
        o["TotalCharges"] = pd.to_numeric(o["TotalCharges"], errors="coerce").fillna(0.0)
        o["charge_diff"] = (o["TotalCharges"] - o["tenure"] * o["MonthlyCharges"]).clip(self.lo_, self.hi_)
        o["n_addons"] = sum((o[c] == "Yes").astype(int) for c in ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"])
        o["auto_pay"] = o["PaymentMethod"].astype(str).str.contains("automatic").astype(int)
        return o

def make_pipe(clf):
    prep = ColumnTransformer([("num", StandardScaler(), NUM_COLS + ["charge_diff", "n_addons", "auto_pay"]),
                              ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False), CAT_COLS)], sparse_threshold=0.0)
    return Pipeline([("feat", TelcoFeatures()), ("prep", prep), ("clf", clf)])

CANDS = {
    "LogReg": make_pipe(LogisticRegression(max_iter=3000, C=0.5)),
    "HistGB (Raw)": make_pipe(HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=4, min_samples_leaf=30, random_state=RANDOM_STATE)),
    "HistGB + Platt": CalibratedClassifierCV(make_pipe(HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=4, min_samples_leaf=30, random_state=RANDOM_STATE)), method="sigmoid", cv=3),
}
fitted = {k: m.fit(train, y_tr) for k, m in CANDS.items()}
P_va = {k: m.predict_proba(val)[:, 1] for k, m in fitted.items()}
P_te = {k: m.predict_proba(test)[:, 1] for k, m in fitted.items()}

R_, C_, CAP = CONFIG["offer_success"], CONFIG["offer_cost"], CONFIG["capacity_frac"]
V_va, V_te = (d["MonthlyCharges"].values * CONFIG["margin"] * CONFIG["lifetime_months"] for d in (val, test))
realized_profit = lambda y, V, mask, r=R_, c=C_: float(np.sum(mask * (y * r * V - c))) / len(y) * 1000

sel_rows = []
for k, p in P_va.items():
    ep = R_ * p * V_va - C_
    sel_rows.append({"Model": k, "Val_AUC": roc_auc_score(y_va, p), "Val_PR_AUC": average_precision_score(y_va, p),
                     "Val_Brier": brier_score_loss(y_va, p), "Profit_per_1k (EP>0)": realized_profit(y_va, V_va, ep > 0)})
sel_df = pd.DataFrame(sel_rows).set_index("Model")
best_name = sel_df["Profit_per_1k (EP>0)"].idxmax()
print("1. Model Selection (Validation):\n", sel_df.round(4).to_string(), f"\nSelected Production Model: {best_name}")

p_best = P_te[best_name]
ep_te = R_ * p_best * V_te - C_
K_te = int(CAP * len(test))
topk_prob = np.zeros(len(test), bool); topk_prob[np.argsort(-p_best)[:K_te]] = True
topk_ep = np.zeros(len(test), bool); topk_ep[[i for i in np.argsort(-ep_te) if ep_te[i] > 0][:K_te]] = True

pol_df = pd.DataFrame([
    {"Policy": name, "Contacted_%": pol.mean() * 100, "Profit_per_1k": realized_profit(y_te, V_te, pol), "Churners_Reached_%": 100 * y_te[pol].sum() / y_te.sum()}
    for name, pol in [("Contact Everybody", np.ones(len(test), bool)), ("Top 10% Churn Prob", topk_prob),
                      ("Top 10% Expected Profit", topk_ep), ("Expected Profit > 0", ep_te > 0), ("Oracle", y_te == 1)]
]).set_index("Policy")
print("\n2. Business Policy Evaluation (Test Set):\n", pol_df.round(2).to_string())

pol_main = ep_te > 0
fair_df = pd.DataFrame([
    {"Group": grp_nm, "Churn_Rate": y_te[m].mean(), "Contacted_%": 100 * pol_main[m].mean(), "Recall": pol_main[m & (y_te == 1)].mean()}
    for grp_nm, m in [("SeniorCitizen=1", test["SeniorCitizen"].values == 1), ("SeniorCitizen=0", test["SeniorCitizen"].values == 0),
                      ("Female", (test["gender"] == "Female").values), ("Male", (test["gender"] == "Male").values)]
]).set_index("Group")
print("\n3. Fairness Audit (Contact Rate & Recall Parity):\n", fair_df.round(3).to_string())

final_model = clone(CANDS[best_name]).fit(pd.concat([train, val], ignore_index=True), np.concatenate([y_tr, y_va]))
joblib.dump(final_model, os.path.join(ARTIFACT_DIR, "churn_model.joblib"))
with open(os.path.join(ARTIFACT_DIR, "model_card.json"), "w") as f:
    json.dump({"model": best_name, "config": CONFIG, "test_auc": round(roc_auc_score(y_te, p_best), 4), "schema_errors": validate_batch(test)}, f, indent=2)

def psi(a, b, bins=10):
    edges = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1))); edges[0], edges[-1] = -np.inf, np.inf
    pa, pb = np.clip(np.histogram(a, edges)[0] / len(a), 1e-4, None), np.clip(np.histogram(b, edges)[0] / len(b), 1e-4, None)
    return float(np.sum((pb - pa) * np.log(pb / pa)))

drifted = test.copy(); drifted["tenure"] = (drifted["tenure"] * 0.5).astype(int)
psi_rep = pd.DataFrame([
    {"Signal": sig, "Normal_PSI": psi(v_tr, v_te), "Drifted_PSI": psi(v_tr, v_dr)}
    for sig, v_tr, v_te, v_dr in [("tenure", train["tenure"], test["tenure"], drifted["tenure"]),
                                  ("MonthlyCharges", train["MonthlyCharges"], test["MonthlyCharges"], drifted["MonthlyCharges"]),
                                  ("Predicted_Score", final_model.predict_proba(train)[:, 1], final_model.predict_proba(test)[:, 1], final_model.predict_proba(drifted)[:, 1])]
]).set_index("Signal")
print("\n4. Production Drift Monitoring (PSI > 0.25 = ALERT):\n", psi_rep.round(4).to_string())

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for k, p in P_va.items():
    fr, mp = calibration_curve(y_va, p, n_bins=10, strategy="quantile")
    axes[0].plot(mp, fr, "o-", label=k)
axes[0].plot([0, 1], [0, 1], "k--"); axes[0].set_title("Calibration Check"); axes[0].legend(fontsize=8)
order = np.argsort(-ep_te)
axes[1].plot(np.arange(1, len(test) + 1) / len(test), np.cumsum((y_te * R_ * V_te - C_)[order]) / len(test) * 1000, label="Model Policy")
axes[1].axvline(pol_main.mean(), color="crimson", ls="--", label="EP > 0 Cutoff"); axes[1].set_title("Cumulative Profit / 1k"); axes[1].legend(fontsize=8)
psi_rep.plot(kind="bar", ax=axes[2], rot=15, title="Production Drift (PSI)")
axes[2].axhline(0.25, color="red", ls="--")
plt.tight_layout(); plt.show()

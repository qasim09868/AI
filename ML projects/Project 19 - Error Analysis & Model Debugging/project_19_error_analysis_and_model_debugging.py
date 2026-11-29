# Problem 19: Error Analysis & Model Debugging (Telco Customer Churn)

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss, f1_score, confusion_matrix

RANDOM_STATE = 42
raw = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv").drop(columns=["customerID"])
raw["TotalCharges"] = pd.to_numeric(raw["TotalCharges"], errors="coerce").fillna(0.0)
raw["Churn"] = raw["Churn"].map({"No": 0, "Yes": 1})

BASE_FEATS = [c for c in raw.columns if c != "Churn"]
NUM_BASE = raw[BASE_FEATS].select_dtypes(include=np.number).columns.tolist()
CAT_BASE = [c for c in BASE_FEATS if c not in NUM_BASE]

i_dev, i_rest = train_test_split(np.arange(len(raw)), test_size=0.4, stratify=raw["Churn"].values, random_state=RANDOM_STATE)
i_val, i_te = train_test_split(i_rest, test_size=0.5, stratify=raw["Churn"].values[i_rest], random_state=RANDOM_STATE)
dev, val, tst = (raw.iloc[i].reset_index(drop=True) for i in (i_dev, i_val, i_te))
y_dev, y_val, y_te = dev["Churn"].values, val["Churn"].values, tst["Churn"].values

def make_pipe(num_c, cat_c, clf=None):
    prep = ColumnTransformer([("num", StandardScaler(), num_c), ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False), cat_c)], sparse_threshold=0.0)
    return Pipeline([("prep", prep), ("clf", clf if clf else HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=4, min_samples_leaf=30, random_state=RANDOM_STATE))])

oof_sum, oof_cnt = np.zeros(len(dev)), np.zeros(len(dev))
for tr, te in RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=RANDOM_STATE).split(dev, y_dev):
    oof_sum[te] += make_pipe(NUM_BASE, CAT_BASE).fit(dev.iloc[tr][BASE_FEATS], y_dev[tr]).predict_proba(dev.iloc[te][BASE_FEATS])[:, 1]
    oof_cnt[te] += 1
p_oof = oof_sum / oof_cnt

grid = np.arange(0.15, 0.75, 0.01)
THR_F1 = float(grid[int(np.argmax([f1_score(y_dev, p_oof >= t) for t in grid]))])
pred = (p_oof >= THR_F1).astype(int)
err = (pred != y_dev).astype(int)
exp_err = np.where(p_oof < THR_F1, p_oof, 1 - p_oof)
tn, fp, fn, tp = confusion_matrix(y_dev, pred).ravel()
print(f"1. Error Breakdown (OOF Thr={THR_F1:.2f}): Total Err={err.mean():.3f} | FN={fn} ({fn/err.sum():.1%}) | FP={fp} ({fp/err.sum():.1%}) | Borderline(|p-thr|<0.15)={err[np.abs(p_oof-THR_F1)<0.15].sum()/err.sum():.1%}")

def add_slices(d):
    s = d.copy()
    s["tenure_bin"] = pd.cut(s["tenure"], [-1, 6, 12, 24, 48, 100], labels=["0-6", "7-12", "13-24", "25-48", "49+"]).astype(str)
    s["charges_bin"] = pd.cut(s["MonthlyCharges"], [0, 35, 60, 80, 200], labels=["<35", "35-60", "60-80", "80+"]).astype(str)
    return s

dev_s, val_s, tst_s = add_slices(dev), add_slices(val), add_slices(tst)
SLICE_COLS = ["Contract", "InternetService", "PaymentMethod", "tenure_bin", "charges_bin", "TechSupport", "OnlineSecurity"]
slices = []
for f in SLICE_COLS:
    for v in dev_s[f].unique():
        m = (dev_s[f].values == v)
        if m.sum() >= 50:
            z = (err[m].sum() - exp_err[m].sum()) / np.sqrt(max((exp_err[m] * (1 - exp_err[m])).sum(), 1e-6))
            slices.append({"Slice": f"{f}={v}", "col": f, "val": v, "n": m.sum(), "Obs_Err": err[m].mean(), "Exp_Err": exp_err[m].mean(), "Excess_Err": err[m].mean() - exp_err[m].mean(), "p": 2 * stats.norm.sf(abs(z))})

sl_df = pd.DataFrame(slices).sort_values("Excess_Err", ascending=False)
sl_df["q_BH"] = np.minimum(1.0, sl_df["p"] * len(sl_df) / np.arange(1, len(sl_df) + 1))
print("\n2. Top Under-Performing Slices (Systematic Failure Modes):\n", sl_df[["Slice", "n", "Obs_Err", "Exp_Err", "Excess_Err", "q_BH"]].head(7).round(4).to_string(index=False))

def engineer(d):
    o = d.copy()
    o["charge_diff"] = o["TotalCharges"] - o["tenure"] * o["MonthlyCharges"]
    o["avg_charge"] = np.where(o["tenure"] > 0, o["TotalCharges"] / o["tenure"].clip(lower=1), o["MonthlyCharges"])
    o["n_addons"] = sum((o[c] == "Yes").astype(int) for c in ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"])
    o["mtm_fiber_new"] = ((o["Contract"] == "Month-to-month") & (o["InternetService"] == "Fiber optic") & (o["tenure"] < 12)).astype(int)
    o["contract_x_net"] = o["Contract"] + "|" + o["InternetService"]
    return o

dev_e, val_e, tst_e = engineer(dev), engineer(val), engineer(tst)
NUM_E, CAT_E = NUM_BASE + ["charge_diff", "avg_charge", "n_addons", "mtm_fiber_new"], CAT_BASE + ["contract_x_net"]

base_mod = make_pipe(NUM_BASE, CAT_BASE).fit(dev[BASE_FEATS], y_dev)
fe_mod = make_pipe(NUM_E, CAT_E).fit(dev_e[NUM_E + CAT_E], y_dev)
rw_mod = make_pipe(NUM_BASE, CAT_BASE).fit(dev[BASE_FEATS], y_dev, clf__sample_weight=1.0 + np.abs(y_dev - p_oof))
ens_val = 0.5 * fe_mod.predict_proba(val_e[NUM_E + CAT_E])[:, 1] + 0.5 * make_pipe(NUM_E, CAT_E, LogisticRegression(C=0.3, max_iter=3000)).fit(dev_e[NUM_E + CAT_E], y_dev).predict_proba(val_e[NUM_E + CAT_E])[:, 1]

top_sl = sl_df.iloc[0]
m_d, m_v = (dev_s[top_sl["col"]] == top_sl["val"]).values, (val_s[top_sl["col"]] == top_sl["val"]).values
spec_mod = make_pipe(NUM_E, CAT_E).fit(dev_e[m_d][NUM_E + CAT_E], y_dev[m_d])
p_spec = base_mod.predict_proba(val[BASE_FEATS])[:, 1].copy()
p_spec[m_v] = 0.5 * p_spec[m_v] + 0.5 * spec_mod.predict_proba(val_e[m_v][NUM_E + CAT_E])[:, 1]

MODELS_VAL = {
    "0. Baseline (HistGB)": base_mod.predict_proba(val[BASE_FEATS])[:, 1],
    "1. Domain Feature Eng.": fe_mod.predict_proba(val_e[NUM_E + CAT_E])[:, 1],
    "2. Error-Driven Reweight": rw_mod.predict_proba(val[BASE_FEATS])[:, 1],
    "3. Slice Specialist Blend": p_spec,
    "4. Hybrid Eng. Ensemble": ens_val,
}

THR_COST = float(grid[int(np.argmin([(3.0 * ((p_oof < t) & (y_dev == 1)).sum() + ((p_oof >= t) & (y_dev == 0)).sum()) for t in grid]))])
fix_rows = []
for name, pv in MODELS_VAL.items():
    yh = pv >= THR_COST
    cost_1k = (3.0 * ((~yh) & (y_val == 1)).sum() + (yh & (y_val == 0)).sum()) / len(y_val) * 1000
    fix_rows.append({"Fix_Strategy": name, "Val_AUC": roc_auc_score(y_val, pv), "Val_PR_AUC": average_precision_score(y_val, pv),
                     "Val_LogLoss": log_loss(y_val, np.clip(pv, 1e-6, 1 - 1e-6)), "Cost_per_1k (Thr=" + f"{THR_COST:.2f})": cost_1k})

fix_df = pd.DataFrame(fix_rows).set_index("Fix_Strategy")
print("\n3. Targeted Fixes & Cost-Optimal Calibration Comparison (Validation):\n", fix_df.round(4).to_string())

fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
top7 = sl_df.head(7).iloc[::-1]
axes[0].barh(top7["Slice"], top7["Obs_Err"], color="crimson", alpha=0.8, label="Observed Error")
axes[0].barh(top7["Slice"], top7["Exp_Err"], color="steelblue", alpha=0.8, label="Expected (Noise Floor)")
axes[0].set_title("Top Failure Slices vs Noise Floor"); axes[0].legend()
fix_df["Val_AUC"].plot(kind="barh", ax=axes[1], color="seagreen", title="Validation ROC-AUC Across Debugging Fixes")
axes[1].set_xlim(fix_df["Val_AUC"].min() - 0.01, fix_df["Val_AUC"].max() + 0.005)
plt.tight_layout(); plt.show()

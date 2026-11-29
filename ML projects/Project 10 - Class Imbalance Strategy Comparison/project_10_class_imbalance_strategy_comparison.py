# Problem 10: Class Imbalance Strategy Comparison (Telco Customer Churn)

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score, brier_score_loss, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_recall_curve, precision_score, recall_score)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import RandomUnderSampler

RANDOM_STATE = 42
raw = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv").drop(columns=["customerID"])
raw["TotalCharges"] = pd.to_numeric(raw["TotalCharges"], errors="coerce").fillna(0.0)
raw["Churn"] = raw["Churn"].map({"No": 0, "Yes": 1})

FEATURES = [c for c in raw.columns if c != "Churn"]
NUM_COLS = raw[FEATURES].select_dtypes(include=np.number).columns.tolist()
CAT_COLS = [c for c in FEATURES if c not in NUM_COLS]
y_full = raw["Churn"].values

rng = np.random.default_rng(1000)
neg, pos = np.where(y_full == 0)[0], np.where(y_full == 1)[0]
idx = np.sort(np.r_[neg, rng.choice(pos, int(round(0.015 / 0.985 * len(neg))), replace=False)])
X, y = raw.iloc[idx][FEATURES].reset_index(drop=True), y_full[idx]
print(f"Imbalanced Dataset: {len(y)} rows | Positives: {y.sum()} ({y.mean():.2%}) | Dummy Accuracy: {1 - y.mean():.2%}")

def make_prep():
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False), CAT_COLS),
    ], sparse_threshold=0.0)

def build_pipe(mname, method):
    w = method == "ClassWeight"
    clf = (LogisticRegression(max_iter=3000, class_weight="balanced" if w else None, random_state=RANDOM_STATE)
           if mname == "LogReg" else RandomForestClassifier(n_estimators=100, min_samples_leaf=3, n_jobs=-1, random_state=RANDOM_STATE, class_weight="balanced_subsample" if w else None))
    smp = {"ROS": RandomOverSampler(random_state=RANDOM_STATE), "RUS": RandomUnderSampler(random_state=RANDOM_STATE), "SMOTE": SMOTE(random_state=RANDOM_STATE)}.get(method)
    return ImbPipeline([("prep", make_prep())] + ([("smp", smp)] if smp else []) + [("clf", clf)])

def best_f1_thr(yt, p):
    P, R, T = precision_recall_curve(yt, p)
    return float(T[np.argmax(2 * P[:-1] * R[:-1] / np.maximum(P[:-1] + R[:-1], 1e-12))])

METHODS = ["Baseline", "ClassWeight", "ROS", "RUS", "SMOTE"]
MODELS = ["LogReg", "RandForest"]
outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE)

rows, pr_curves = [], {}
for mname in MODELS:
    pr_curves[mname] = {}
    for m in METHODS:
        p_oof = np.zeros(len(y))
        yh_def, yh_tun = np.zeros(len(y), dtype=int), np.zeros(len(y), dtype=int)
        for tr, te in outer.split(X, y):
            p_te = build_pipe(mname, m).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
            p_oof[te] = p_te
            yh_def[te] = (p_te >= 0.5).astype(int)
            p_in = cross_val_predict(build_pipe(mname, m), X.iloc[tr], y[tr], cv=inner, method="predict_proba")[:, 1]
            yh_tun[te] = (p_te >= best_f1_thr(y[tr], p_in)).astype(int)
        pr_curves[mname][m] = p_oof
        for pol, yh in [("thr=0.5", yh_def), ("thr=tuned", yh_tun)]:
            tn, fp, fn, tp = confusion_matrix(y, yh).ravel()
            rows.append({
                "Model": mname, "Method": m, "Policy": pol,
                "PR_AUC": average_precision_score(y, p_oof), "ROC_AUC": roc_auc_score(y, p_oof),
                "Precision": precision_score(y, yh, zero_division=0), "Recall": recall_score(y, yh),
                "F1": f1_score(y, yh), "MCC": matthews_corrcoef(y, yh),
                "Brier": brier_score_loss(y, p_oof), "Cost_per_1k (FN=10x)": (fn * 10 + fp) / len(y) * 1000
            })

res = pd.DataFrame(rows)
print("\nStrategy Comparison (5-Fold Out-of-Fold):\n", res.set_index(["Model", "Method", "Policy"]).round(4).to_string())

Xp = make_prep().fit_transform(X)
Xs, ys = SMOTE(random_state=RANDOM_STATE).fit_resample(Xp, y)
ap_leaky = average_precision_score(y, cross_val_predict(LogisticRegression(max_iter=3000), Xs, ys, cv=outer, method="predict_proba")[:, 1][:len(y)])
ap_clean = res[(res.Model == "LogReg") & (res.Method == "SMOTE")]["PR_AUC"].iloc[0]
print(f"\nLeakage Check (LogReg SMOTE PR-AUC) -> Outside CV (Leaky): {ap_leaky:.4f} vs Inside CV (Clean): {ap_clean:.4f}")

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
sns.barplot(data=res[res.Policy == "thr=tuned"], x="Method", y="PR_AUC", hue="Model", ax=axes[0])
axes[0].axhline(y.mean(), color="red", ls="--", label="Random"); axes[0].set_title("PR-AUC by Strategy"); axes[0].tick_params(axis="x", rotation=20)
sns.barplot(data=res[res.Policy == "thr=tuned"], x="Method", y="F1", hue="Model", ax=axes[1])
axes[1].set_title("F1 Score (Tuned Threshold)"); axes[1].tick_params(axis="x", rotation=20)
for m in METHODS:
    P, R, _ = precision_recall_curve(y, pr_curves["LogReg"][m])
    axes[2].plot(R, P, label=f"{m} ({average_precision_score(y, pr_curves['LogReg'][m]):.3f})")
axes[2].set_title("LogReg Precision-Recall Curves"); axes[2].set_xlabel("Recall"); axes[2].set_ylabel("Precision"); axes[2].legend(fontsize=8)
plt.tight_layout(); plt.show()

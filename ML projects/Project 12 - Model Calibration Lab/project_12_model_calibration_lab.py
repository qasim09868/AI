# Problem 12: Model Calibration Lab (Telco Customer Churn)

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.special import expit, logit
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import LinearSVC
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss

RANDOM_STATE = 42
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv").drop(columns=["customerID"])
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})

FEATURES = [c for c in df.columns if c != "Churn"]
NUM_COLS = df[FEATURES].select_dtypes(include=np.number).columns.tolist()
CAT_COLS = [c for c in FEATURES if c not in NUM_COLS]
X, y = df[FEATURES], df["Churn"].values

i_tr, i_rest = train_test_split(np.arange(len(df)), test_size=0.5, stratify=y, random_state=RANDOM_STATE)
i_cal, i_te = train_test_split(i_rest, test_size=0.5, stratify=y[i_rest], random_state=RANDOM_STATE)
X_tr, X_cal, X_te = X.iloc[i_tr], X.iloc[i_cal], X.iloc[i_te]
y_tr, y_cal, y_te = y[i_tr], y[i_cal], y[i_te]

def make_prep():
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False), CAT_COLS),
    ], sparse_threshold=0.0)

MODELS = {
    "LogReg (Balanced)": LogisticRegression(max_iter=3000, class_weight="balanced", random_state=RANDOM_STATE),
    "RandomForest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE),
    "GaussianNB": GaussianNB(),
    "LinearSVC": LinearSVC(C=0.5, max_iter=20000, random_state=RANDOM_STATE),
    "HistGradBoost": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, early_stopping=False, random_state=RANDOM_STATE),
}

def ece_score(yt, p, n_bins=10):
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    b = np.digitize(p, edges[1:-1])
    return sum((b == k).mean() * abs(yt[b == k].mean() - p[b == k].mean()) for k in np.unique(b))

def eval_cal(yt, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    slope = LogisticRegression(C=1e6, max_iter=2000).fit(logit(p).reshape(-1, 1), yt).coef_[0, 0]
    return {"AUC": roc_auc_score(yt, p), "Brier": brier_score_loss(yt, p), "LogLoss": log_loss(yt, p),
            "ECE": ece_score(yt, p), "Cal_Slope": slope, "Cost_per_1k": (((p < 0.25) & (yt == 1)).sum() * 3 + ((p >= 0.25) & (yt == 0)).sum()) / len(yt) * 1000}

P_TE, rows = {}, []
for name, clf in MODELS.items():
    pipe = Pipeline([("prep", make_prep()), ("clf", clf)]).fit(X_tr, y_tr)
    get_s = lambda Xd: (logit(np.clip(pipe.predict_proba(Xd)[:, 1], 1e-6, 1 - 1e-6)), np.clip(pipe.predict_proba(Xd)[:, 1], 1e-6, 1 - 1e-6)) if hasattr(pipe[-1], "predict_proba") else (pipe.decision_function(Xd), expit(pipe.decision_function(Xd)))
    s_cal, _ = get_s(X_cal)
    s_te, p_raw = get_s(X_te)

    platt = LogisticRegression(C=1e6, max_iter=2000).fit(s_cal.reshape(-1, 1), y_cal)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(s_cal, y_cal)

    P_TE[(name, "Raw")] = p_raw
    P_TE[(name, "Platt")] = platt.predict_proba(s_te.reshape(-1, 1))[:, 1]
    P_TE[(name, "Isotonic")] = iso.predict(s_te)

    for cal in ["Raw", "Platt", "Isotonic"]:
        rows.append({"Model": name, "Calibrator": cal, **eval_cal(y_te, P_TE[(name, cal)])})

res = pd.DataFrame(rows).set_index(["Model", "Calibrator"])
print("Calibration Assessment & Improvement:\n", res.round(4).to_string())

imp_rows = []
for name in MODELS:
    raw = res.loc[(name, "Raw")]
    for cal in ["Platt", "Isotonic"]:
        c = res.loc[(name, cal)]
        imp_rows.append({"Model": name, "Method": cal, "ECE_Drop_%": (raw["ECE"] - c["ECE"]) / raw["ECE"] * 100,
                         "Brier_Diff": c["Brier"] - raw["Brier"], "LogLoss_Diff": c["LogLoss"] - raw["LogLoss"]})
print("\nQuantitative Improvement (Negative Diff = Better):\n", pd.DataFrame(imp_rows).set_index(["Model", "Method"]).round(4).to_string())

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, name in zip(axes.ravel(), MODELS):
    ax.plot([0, 1], [0, 1], "k--", label="Perfect")
    for cal, col in zip(["Raw", "Platt", "Isotonic"], ["crimson", "steelblue", "seagreen"]):
        frac, mp = calibration_curve(y_te, P_TE[(name, cal)], n_bins=10, strategy="quantile")
        ax.plot(mp, frac, "o-", color=col, label=f"{cal} (ECE={res.loc[(name, cal), 'ECE']:.3f})")
    ax.set_title(name); ax.set_xlabel("Predicted Prob"); ax.set_ylabel("Observed Freq"); ax.legend(fontsize=8)
sns.heatmap(res["ECE"].unstack("Calibrator")[["Raw", "Platt", "Isotonic"]], annot=True, fmt=".4f", cmap="YlOrRd", ax=axes.ravel()[-1])
axes.ravel()[-1].set_title("ECE Comparison (Lower=Better)")
plt.tight_layout(); plt.show()

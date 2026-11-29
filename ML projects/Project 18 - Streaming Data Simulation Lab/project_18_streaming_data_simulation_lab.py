# Problem 18: Streaming Data Simulation Lab (Telco Customer Churn)

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import roc_auc_score, log_loss

RANDOM_STATE = 42
raw = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv").drop(columns=["customerID"])
raw["TotalCharges"] = pd.to_numeric(raw["TotalCharges"], errors="coerce").fillna(0.0)
raw["Churn"] = raw["Churn"].map({"No": 0, "Yes": 1})

FEATURES = [c for c in raw.columns if c != "Churn"]
NUM_COLS = raw[FEATURES].select_dtypes(include=np.number).columns.tolist()
CAT_COLS = [c for c in FEATURES if c not in NUM_COLS]

i_init, i_rest = train_test_split(np.arange(len(raw)), train_size=0.25, stratify=raw["Churn"].values, random_state=RANDOM_STATE)
i_ref, i_pool = train_test_split(i_rest, train_size=0.15, stratify=raw["Churn"].values[i_rest], random_state=RANDOM_STATE)
init_df, ref_df, pool_df = (raw.iloc[i].reset_index(drop=True) for i in (i_init, i_ref, i_pool))

prep = ColumnTransformer([("num", StandardScaler(), NUM_COLS), ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False), CAT_COLS)], sparse_threshold=0.0).fit(init_df[FEATURES])
X_init, y_init = prep.transform(init_df[FEATURES]), init_df["Churn"].values
X_ref, y_ref = prep.transform(ref_df[FEATURES]), ref_df["Churn"].values
X_pool, y_pool = prep.transform(pool_df[FEATURES]), pool_df["Churn"].values
is_mtm = (pool_df["Contract"] == "Month-to-month").values

N_BATCH, BATCH, T_DRIFT = 70, 200, 25
def make_stream(scenario, seed=100):
    rng = np.random.default_rng(seed)
    X_b, y_b = [], []
    for t in range(N_BATCH):
        idx = rng.choice(len(pool_df), BATCH, replace=True)
        yb = y_pool[idx].copy()
        lam = 0.55 if (scenario == "Sudden Drift" and t >= T_DRIFT) else (0.55 * min(1.0, (t - T_DRIFT + 1) / 15) if (scenario == "Gradual Drift" and t >= T_DRIFT) else 0.0)
        if lam > 0:
            m = is_mtm[idx]
            yb[m & (yb == 1) & (rng.random(BATCH) < lam)] = 0
            yb[~m & (yb == 0) & (rng.random(BATCH) < lam)] = 1
        X_b.append(X_pool[idx]); y_b.append(yb)
    return X_b, y_b

fit_lr = lambda X, y: LogisticRegression(max_iter=1000).fit(X, y)
def fit_sgd(X, y):
    m = SGDClassifier(loss="log_loss", alpha=1e-4, learning_rate="constant", eta0=0.02, random_state=RANDOM_STATE)
    for _ in range(5): m.partial_fit(X, y, classes=[0, 1])
    return m

BASE_LR = fit_lr(X_init, y_init)
REF_SCORES = BASE_LR.predict_proba(X_ref)[:, 1]

def simulate(X_b, y_b, mode):
    model = fit_sgd(X_init, y_init) if mode == "Incremental SGD" else fit_lr(X_init, y_init)
    aucs, lls, retrains, buffer = [], [], [], []
    ph_m, ph_M, ph_mean, ph_n, ks_win, cooldown = 0.0, 0.0, 0.0, 0, [], 0

    for t, (Xb, yb) in enumerate(zip(X_b, y_b)):
        pb = model.predict_proba(Xb)[:, 1]
        aucs.append(roc_auc_score(yb, pb) if len(np.unique(yb)) > 1 else np.nan)
        lls.append(log_loss(yb, np.clip(pb, 1e-6, 1 - 1e-6), labels=[0, 1]))
        buffer.append((Xb, yb))
        cooldown = max(0, cooldown - 1)

        if mode == "Incremental SGD":
            model.partial_fit(Xb, yb)
        elif mode == "Periodic Retrain" and t > 0 and t % 15 == 0:
            Xw, yw = np.vstack([b[0] for b in buffer[-8:]]), np.concatenate([b[1] for b in buffer[-8:]])
            if len(np.unique(yw)) > 1: model = fit_lr(Xw, yw); retrains.append(t)
        elif mode == "Triggered (Page-Hinkley)":
            for e in ((pb >= 0.5).astype(int) != yb).astype(int):
                ph_n += 1; ph_mean += (e - ph_mean) / ph_n
                ph_m = 0.999 * ph_m + (e - ph_mean - 0.01); ph_M = min(ph_M, ph_m)
            if (ph_m - ph_M) > 35.0 and cooldown == 0 and t >= 5:
                Xw, yw = np.vstack([b[0] for b in buffer[-8:]]), np.concatenate([b[1] for b in buffer[-8:]])
                if len(np.unique(yw)) > 1:
                    model = fit_lr(Xw, yw); retrains.append(t); cooldown = 6; ph_m = ph_M = ph_mean = ph_n = 0
        elif mode == "Triggered (Label-Free KS)":
            ks_win.append(pb); ks_win = ks_win[-3:]
            if len(ks_win) == 3 and ks_2samp(np.concatenate(ks_win), REF_SCORES).pvalue < 1e-3 and cooldown == 0:
                Xw, yw = np.vstack([b[0] for b in buffer[-8:]]), np.concatenate([b[1] for b in buffer[-8:]])
                if len(np.unique(yw)) > 1:
                    model = fit_lr(Xw, yw); retrains.append(t); cooldown = 6; ks_win = []
    return np.array(aucs), np.array(lls), retrains

STRATS = ["Static", "Incremental SGD", "Periodic Retrain", "Triggered (Page-Hinkley)", "Triggered (Label-Free KS)"]
SCENARIOS = ["Stationary", "Sudden Drift", "Gradual Drift"]
summary_rows, curves = [], {}

for sc in SCENARIOS:
    X_b, y_b = make_stream(sc)
    curves[sc] = {}
    for st in STRATS:
        aucs, lls, retrains = simulate(X_b, y_b, st)
        curves[sc][st] = pd.Series(aucs).rolling(3, min_periods=1).mean().values
        summary_rows.append({
            "Scenario": sc, "Strategy": st,
            "Pre_Drift_AUC": np.nanmean(aucs[:T_DRIFT]), "Post_Drift_AUC": np.nanmean(aucs[T_DRIFT:]),
            "Post_LogLoss": np.nanmean(lls[T_DRIFT:]), "Retrain_Count": len(retrains), "Trigger_Batches": str(retrains)
        })

res = pd.DataFrame(summary_rows)
print("Streaming Simulation Performance & Automatic Retraining:\n", res.set_index(["Scenario", "Strategy"]).round(4).to_string())

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
for ax, sc in zip(axes, SCENARIOS):
    for st in STRATS:
        ax.plot(curves[sc][st], label=st, lw=1.6)
    ax.axvline(T_DRIFT, color="k", ls="--", label="Drift Starts")
    ax.set_title(sc); ax.set_xlabel("Batch"); ax.grid(alpha=0.3)
axes[0].set_ylabel("Rolling ROC-AUC"); axes[0].legend(fontsize=7)
plt.tight_layout(); plt.show()

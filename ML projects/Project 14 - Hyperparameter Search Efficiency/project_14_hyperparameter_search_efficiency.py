# Problem 14: Hyperparameter Search Efficiency (Telco Customer Churn)

import warnings
warnings.filterwarnings("ignore")

import time
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
from sklearn.metrics import roc_auc_score

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False

RANDOM_STATE = 42
raw = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv").drop(columns=["customerID"])
raw["TotalCharges"] = pd.to_numeric(raw["TotalCharges"], errors="coerce").fillna(0.0)
raw["Churn"] = raw["Churn"].map({"No": 0, "Yes": 1})

FEATURES = [c for c in raw.columns if c != "Churn"]
NUM_COLS = raw[FEATURES].select_dtypes(include=np.number).columns.tolist()
CAT_COLS = [c for c in FEATURES if c not in NUM_COLS]

X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(raw[FEATURES], raw["Churn"].values, test_size=0.3, stratify=raw["Churn"].values, random_state=RANDOM_STATE)
enc = ColumnTransformer([("num", "passthrough", NUM_COLS), ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False), CAT_COLS)], sparse_threshold=0.0).fit(X_tr_raw)
Xtr, Xte = enc.transform(X_tr_raw), enc.transform(X_te_raw)

idx_tune, _ = train_test_split(np.arange(len(Xtr)), train_size=2500, stratify=y_tr, random_state=RANDOM_STATE)
Xtune, ytune = Xtr[idx_tune], y_tr[idx_tune]

SPACE = {
    "learning_rate": ("log", 0.01, 0.3), "max_depth": ("int", 2, 10),
    "max_leaf_nodes": ("int", 8, 64), "min_samples_leaf": ("int", 10, 120),
    "l2_regularization": ("log", 1e-3, 10.0), "max_iter": ("int", 50, 400),
}
PARAMS = list(SPACE)
D = len(PARAMS)
DEFAULT_CFG = dict(learning_rate=0.1, max_depth=None, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=0.0, max_iter=100)

def u_to_cfg(u):
    return {p: (float(f"{np.exp(np.log(lo) + (np.log(hi) - np.log(lo)) * ui):.4g}") if k == "log" else int(round(lo + (hi - lo) * ui)))
            for p, ui in zip(PARAMS, u) for k, lo, hi in [SPACE[p]]}

def cfg_to_u(cfg):
    return np.clip([((np.log(cfg[p]) - np.log(lo)) / (np.log(hi) - np.log(lo)) if k == "log" else (cfg[p] - lo) / (hi - lo))
                    for p in PARAMS for k, lo, hi in [SPACE[p]]], 0, 1)

make_clf = lambda cfg: HistGradientBoostingClassifier(early_stopping=False, random_state=RANDOM_STATE, **cfg)
CV3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
CACHE = {}

def evaluate(cfg):
    key = tuple(sorted(cfg.items()))
    if key not in CACHE:
        t0 = time.perf_counter()
        CACHE[key] = (float(cross_val_score(make_clf(cfg), Xtune, ytune, cv=CV3, scoring="roc_auc").mean()), time.perf_counter() - t0)
    return CACHE[key]

base_score, _ = evaluate(DEFAULT_CFG)

GRID_AXES = {
    "learning_rate": [0.02, 0.15], "max_leaf_nodes": [12, 48],
    "min_samples_leaf": [15, 80], "max_iter": [80, 250],
}
grid_cfgs = [{**dict(zip(GRID_AXES, v)), "max_depth": 6, "l2_regularization": 0.1} for v in itertools.product(*GRID_AXES.values())]
BUDGET = len(grid_cfgs)

def run_search(method, seed):
    rng = np.random.default_rng(seed)
    cfgs, scores, times, ovhs = [], [], [], []
    if method == "Grid":
        for c in grid_cfgs:
            s, dt = evaluate(c); cfgs.append(c); scores.append(s); times.append(dt); ovhs.append(0.0)
    elif method == "Random":
        for _ in range(BUDGET):
            c = u_to_cfg(rng.random(D)); s, dt = evaluate(c); cfgs.append(c); scores.append(s); times.append(dt); ovhs.append(0.0)
    elif method == "Bayes_GP":
        U, y_obs = [], []
        for _ in range(5):
            u = rng.random(D); c = u_to_cfg(u); s, dt = evaluate(c)
            U.append(u); y_obs.append(s); cfgs.append(c); scores.append(s); times.append(dt); ovhs.append(0.0)
        while len(y_obs) < BUDGET:
            t0 = time.perf_counter()
            gp = GaussianProcessRegressor(kernel=ConstantKernel(1.0) * Matern(nu=2.5) + WhiteKernel(1e-2), normalize_y=True, random_state=seed).fit(np.array(U), np.array(y_obs))
            cand = np.vstack([rng.random((1500, D)), np.clip(U[int(np.argmax(y_obs))] + 0.08 * rng.standard_normal((500, D)), 0, 1)])
            mu, sd = gp.predict(cand, return_std=True); sd = np.maximum(sd, 1e-9)
            z = (mu - max(y_obs) - 0.01 * np.std(y_obs)) / sd
            u_next = cand[int(np.argmax((mu - max(y_obs)) * norm.cdf(z) + sd * norm.pdf(z)))]
            ovh = time.perf_counter() - t0
            c = u_to_cfg(u_next); s, dt = evaluate(c)
            U.append(u_next); y_obs.append(s); cfgs.append(c); scores.append(s); times.append(dt); ovhs.append(ovh)
    elif method == "Bayes_TPE":
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=5))
        for _ in range(BUDGET):
            t0 = time.perf_counter(); trial = study.ask()
            c = {p: (float(f"{trial.suggest_float(p, lo, hi, log=True):.4g}") if k == "log" else trial.suggest_int(p, lo, hi)) for p in PARAMS for k, lo, hi in [SPACE[p]]}
            ovh = time.perf_counter() - t0; s, dt = evaluate(c)
            t1 = time.perf_counter(); study.tell(trial, s); ovh += time.perf_counter() - t1
            cfgs.append(c); scores.append(s); times.append(dt); ovhs.append(ovh)
    return {"cfgs": cfgs, "scores": np.array(scores), "cum_t": np.cumsum(np.array(times) + np.array(ovhs)), "ovh_pct": 100 * sum(ovhs) / (sum(times) + sum(ovhs))}

METHODS = ["Grid", "Random", "Bayes_GP"] + (["Bayes_TPE"] if HAS_OPTUNA else [])
runs = {m: [run_search(m, 1000 + r) for r in range(1 if m == "Grid" else 3)] for m in METHODS}
F_STAR = max(r["scores"].max() for rs in runs.values() for r in rs)
T90 = base_score + 0.9 * (F_STAR - base_score)

rows = []
for m, rs in runs.items():
    curves = np.array([np.maximum.accumulate(r["scores"]) for r in rs])
    test_aucs = [roc_auc_score(y_te, make_clf(r["cfgs"][int(np.argmax(r["scores"]))]).fit(Xtr, y_tr).predict_proba(Xte)[:, 1]) for r in rs]
    hits = [int(np.where(c >= T90)[0][0]) + 1 if (c >= T90).any() else BUDGET for c in curves]
    rows.append({
        "Method": m, "Best_CV_AUC": curves[:, -1].mean(), "Test_AUC": np.mean(test_aucs),
        "Evals_to_90%_Gain": np.median(hits), "Mean_Regret": float(np.mean(F_STAR - curves)),
        "Total_Time_s": np.mean([r["cum_t"][-1] for r in rs]), "Overhead_%": np.mean([r["ovh_pct"] for r in rs])
    })

res = pd.DataFrame(rows).set_index("Method")
print(f"Default CV AUC: {base_score:.4f} | Best Found (F*): {F_STAR:.4f} | Budget: {BUDGET} evals\n")
print(res.round(4).to_string())

all_cfg = [c for rs in runs.values() for r in rs for c in r["cfgs"]]
all_sc = [s for rs in runs.values() for r in rs for s in r["scores"]]
U_all = np.array([cfg_to_u({p: (c[p] if c[p] is not None else 6) for p in PARAMS}) for c in all_cfg])
imp = pd.Series(RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE).fit(U_all, all_sc).feature_importances_, index=PARAMS).sort_values()

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for m, rs in runs.items():
    axes[0].plot(range(1, BUDGET + 1), np.mean([np.maximum.accumulate(r["scores"]) for r in rs], axis=0), marker="o", markersize=4, label=m)
axes[0].axhline(base_score, color="gray", ls="--", label="Default"); axes[0].set_title("Convergence Efficiency (Best CV AUC vs Evals)")
axes[0].set_xlabel("Evaluations"); axes[0].set_ylabel("Best CV ROC-AUC"); axes[0].legend()
imp.plot(kind="barh", ax=axes[1], color="steelblue", title="Hyperparameter Importance")
plt.tight_layout(); plt.show()

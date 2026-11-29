# Problem 2: Missing Data Mechanism Analysis (Telco Customer Churn)

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, IterativeImputer
from sklearn.linear_model import LogisticRegression, BayesianRidge
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

RANDOM_STATE = 42
raw = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv").drop(columns=["customerID"])
raw["TotalCharges"] = pd.to_numeric(raw["TotalCharges"], errors="coerce")
print("Real missing:", raw.isna().sum()[raw.isna().sum() > 0].to_dict(), "| tenure==0 count:", (raw["tenure"] == 0).sum())

df_true = raw.copy()
df_true["TotalCharges"] = df_true["TotalCharges"].fillna(0.0)
df_true["Churn"] = df_true["Churn"].map({"No": 0, "Yes": 1})
y = df_true["Churn"].values
BASE_COLS = [c for c in df_true.columns if c != "Churn"]
NUM_COLS = df_true[BASE_COLS].select_dtypes(include=np.number).columns.tolist()
CAT_COLS = [c for c in BASE_COLS if c not in NUM_COLS]
df_true[NUM_COLS] = df_true[NUM_COLS].astype(float)

def inject_missing(d_true, rng):
    d, n = d_true.copy(), len(d_true)
    d.loc[rng.random(n) < 0.10, "TotalCharges"] = np.nan
    p_mar = 1 / (1 + np.exp(-(-3.0 + 1.8 * (d_true["Contract"] == "Month-to-month") + 1.0 * (d_true["InternetService"] == "Fiber optic"))))
    d.loc[rng.random(n) < p_mar, "tenure"] = np.nan
    d.loc[rng.random(n) < np.where(d_true["SeniorCitizen"] == 1, 0.45, 0.12), "SeniorCitizen"] = np.nan
    return d

MISS_COLS = ["TotalCharges", "tenure", "SeniorCitizen"]
TRUTH = {"TotalCharges": "MCAR", "tenure": "MAR", "SeniorCitizen": "MNAR"}
df_miss = inject_missing(df_true, np.random.default_rng(RANDOM_STATE))

print(pd.DataFrame({"missing_%": (df_miss[MISS_COLS].isna().mean() * 100).round(2), "truth": pd.Series(TRUTH)}))

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].imshow(df_miss[MISS_COLS].isna().values[:400], aspect="auto", cmap="gray_r")
axes[0].set_xticks(range(len(MISS_COLS))); axes[0].set_xticklabels(MISS_COLS, rotation=20); axes[0].set_title("Nullity Matrix (first 400)")
(df_miss[MISS_COLS].isna().mean() * 100).plot(kind="bar", ax=axes[1], color="steelblue", rot=20, title="% Missing")
sns.heatmap(df_miss[MISS_COLS].isna().astype(int).corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=axes[2])
axes[2].set_title("Nullity Correlation"); plt.tight_layout(); plt.show()

fig, axes = plt.subplots(1, 3, figsize=(14, 3.5), sharey=True)
for j, col in enumerate(MISS_COLS):
    (df_miss[col].isna().groupby(df_miss["Contract"]).mean() * 100).plot(kind="bar", ax=axes[j], color="darkorange", rot=15, title=f"{col} % by Contract")
    axes[j].axhline(df_miss[col].isna().mean() * 100, color="k", ls="--")
plt.tight_layout(); plt.show()

def little_mcar_test(data, max_iter=200, tol=1e-6):
    X = np.asarray(data, dtype=float)
    obs = ~np.isnan(X)
    X, obs = X[obs.any(axis=1)], obs[obs.any(axis=1)]
    n, p = X.shape
    patterns, inv = np.unique(obs, axis=0, return_inverse=True)
    mu, sigma = np.nanmean(X, axis=0), np.diag(np.nanvar(X, axis=0)) + 1e-6 * np.eye(p)
    for _ in range(max_iter):
        S1, S2 = np.zeros(p), np.zeros((p, p))
        for k, pt in enumerate(patterns):
            rows, o, m = np.where(inv.ravel() == k)[0], np.where(pt)[0], np.where(~pt)[0]
            Xk = X[rows]
            if len(m) == 0:
                Xhat, C = Xk, np.zeros((p, p))
            else:
                B = sigma[np.ix_(m, o)] @ np.linalg.inv(sigma[np.ix_(o, o)])
                Xhat = Xk.copy()
                Xhat[:, m] = mu[m] + (Xk[:, o] - mu[o]) @ B.T
                C = np.zeros((p, p))
                C[np.ix_(m, m)] = sigma[np.ix_(m, m)] - B @ sigma[np.ix_(m, o)].T
            S1 += Xhat.sum(axis=0); S2 += Xhat.T @ Xhat + len(rows) * C
        mu_new = S1 / n
        sigma_new = S2 / n - np.outer(mu_new, mu_new) + 1e-8 * np.eye(p)
        if max(np.abs(mu_new - mu).max(), np.abs(sigma_new - sigma).max()) < tol:
            break
        mu, sigma = mu_new, sigma_new
    d2, dof = 0.0, -p
    for k, pt in enumerate(patterns):
        rows, o = np.where(inv.ravel() == k)[0], np.where(pt)[0]
        diff = X[rows][:, o].mean(axis=0) - mu[o]
        d2 += len(rows) * diff @ np.linalg.inv(sigma[np.ix_(o, o)]) @ diff
        dof += len(o)
    return d2, dof, stats.chi2.sf(d2, dof)

blk = df_miss[NUM_COLS].copy()
blk["Contract"] = df_miss["Contract"].astype("category").cat.codes.astype(float)
chi2_v, dof, p_val = little_mcar_test(blk)
print(f"\nLittle's MCAR Test: chi2={chi2_v:.1f}, df={dof}, p={p_val:.3g}")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
verdicts = []
for col in MISS_COLS:
    M = df_miss[col].isna().astype(int).values
    pvals = []
    for other in BASE_COLS:
        if other == col: continue
        ok = df_miss[other].notna()
        if other in CAT_COLS or df_miss[other].nunique() <= 2:
            ct = pd.crosstab(df_miss.loc[ok, other], M[ok])
            if ct.shape[0] > 1 and ct.shape[1] > 1:
                pvals.append(stats.chi2_contingency(ct)[1])
        else:
            pvals.append(stats.mannwhitneyu(df_miss.loc[ok & (M == 1), other], df_miss.loc[ok & (M == 0), other])[1])
    n_sig = sum(p * len(pvals) < 0.05 for p in pvals)

    X_sub = df_miss[BASE_COLS + ["Churn"]].drop(columns=[col])
    num_s = [c for c in X_sub.columns if c not in CAT_COLS]
    pre = ColumnTransformer([("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num_s),
                             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS)])
    auc_m = cross_val_score(Pipeline([("pre", pre), ("lr", LogisticRegression(max_iter=1000))]), X_sub, M, cv=skf, scoring="roc_auc").mean()

    Xo = df_miss.drop(columns=[col]).copy()
    for c in CAT_COLS: Xo[c] = Xo[c].astype("category").cat.codes
    obs, mis = np.where(M == 0)[0], np.where(M == 1)[0]
    hgb = HistGradientBoostingRegressor(max_iter=150, random_state=RANDOM_STATE)
    r_obs = df_true[col].values[obs] - cross_val_predict(hgb, Xo.iloc[obs], df_true[col].values[obs], cv=5)
    r_mis = df_true[col].values[mis] - hgb.fit(Xo.iloc[obs], df_true[col].values[obs]).predict(Xo.iloc[mis])
    _, p_cond = stats.ttest_ind(r_mis, r_obs, equal_var=False)
    std_eff = (r_mis.mean() - r_obs.mean()) / df_true[col].std()

    det = "MNAR" if (p_cond < 0.01 and abs(std_eff) > 0.10) else ("MAR" if (auc_m > 0.60 or n_sig > 0) else "MCAR")
    verdicts.append({"col": col, "truth": TRUTH[col], "sig_tests": n_sig, "miss_AUC": round(auc_m, 3), "oracle_p": round(p_cond, 4), "detected": det})

print("\nMechanism Diagnostics:\n", pd.DataFrame(verdicts).to_string(index=False))

def make_imp(name, seed):
    if name == "Median": return SimpleImputer(strategy="median")
    if name == "MICE": return IterativeImputer(estimator=BayesianRidge(), max_iter=10, random_state=seed)
    return SimpleImputer(strategy="median", add_indicator=True)

STRATEGIES = ["Oracle", "Median", "MICE", "Median+Indicator"]
down_rows, imp_rows = [], []

for seed in range(5):
    dm = inject_missing(df_true, np.random.default_rng(100 + seed))
    tr, te = train_test_split(np.arange(len(dm)), test_size=0.2, stratify=y, random_state=seed)
    for st in STRATEGIES:
        X_src = df_true[BASE_COLS] if st == "Oracle" else dm[BASE_COLS]
        enc = ColumnTransformer([("num", "passthrough", NUM_COLS), ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False), CAT_COLS)], sparse_threshold=0.0)
        pipe = Pipeline([("enc", enc), ("imp", make_imp(st, seed))])
        Xtr_i, Xte_i = pipe.fit_transform(X_src.iloc[tr]), pipe.transform(X_src.iloc[te])
        if st in ("Median", "MICE"):
            for col in MISS_COLS:
                mask = X_src.iloc[te][col].isna().values
                tr_v, im_v = df_true.iloc[te][col].values[mask], Xte_i[mask, NUM_COLS.index(col)]
                imp_rows.append({"strategy": st, "column": col, "nrmse": np.sqrt(np.mean((im_v - tr_v)**2)) / df_true[col].std(), "bias": np.mean(im_v - tr_v) / df_true[col].std()})
        sc = StandardScaler().fit(Xtr_i)
        Xtr_s, Xte_s = sc.transform(Xtr_i), sc.transform(Xte_i)
        for mname, m in [("LogReg", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)), ("RandForest", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1))]:
            p = m.fit(Xtr_s, y[tr]).predict_proba(Xte_s)[:, 1]
            down_rows.append({"strategy": st, "model": mname, "roc_auc": roc_auc_score(y[te], p), "pr_auc": average_precision_score(y[te], p), "f1": f1_score(y[te], (p >= 0.5).astype(int))})

down = pd.DataFrame(down_rows)
print("\nDownstream Model Impact (Mean across 5 seeds):\n", down.groupby(["model", "strategy"])[["roc_auc", "pr_auc", "f1"]].mean().round(4))
print("\nImputation Quality:\n", pd.DataFrame(imp_rows).groupby(["strategy", "column"])[["nrmse", "bias"]].mean().round(3))

down.pivot_table(index="strategy", columns="model", values="roc_auc").loc[STRATEGIES].plot(kind="bar", rot=15, title="Downstream ROC-AUC by Imputation Strategy")
plt.ylim(0.75, 0.87); plt.tight_layout(); plt.show()

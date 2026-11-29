# Problem 13: Causal Inference vs Prediction (Telco Customer Churn)

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import logit
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score

RANDOM_STATE = 42
raw = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
raw["TotalCharges"] = pd.to_numeric(raw["TotalCharges"], errors="coerce").fillna(0.0)
d = raw[raw["InternetService"] != "No"].reset_index(drop=True)

T = (d["TechSupport"] == "Yes").astype(int).values
Y = (d["Churn"] == "Yes").astype(int).values
X_PRE = ["gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
         "MultipleLines", "InternetService", "Contract", "PaperlessBilling", "PaymentMethod"]

num_c = [c for c in X_PRE if pd.api.types.is_numeric_dtype(d[c])]
cat_c = [c for c in X_PRE if c not in num_c]
ct = ColumnTransformer([("num", StandardScaler(), num_c), ("cat", OneHotEncoder(drop="first", sparse_output=False), cat_c)], sparse_threshold=0.0)
Z = ct.fit_transform(d[X_PRE])
names = [nm.split("__", 1)[1] for nm in ct.get_feature_names_out()]

def smd(M, t, w=None):
    w = np.ones(len(t)) if w is None else w
    mt, mc = np.average(M[t == 1], axis=0, weights=w[t == 1]), np.average(M[t == 0], axis=0, weights=w[t == 0])
    sd = np.sqrt((M[t == 1].var(axis=0) + M[t == 0].var(axis=0)) / 2)
    return (mt - mc) / np.where(sd == 0, 1, sd)

smd_raw = pd.Series(smd(Z, T), index=names)
print("Top Confounders (|SMD| > 0.1 = Imbalanced):\n", smd_raw.reindex(smd_raw.abs().sort_values(ascending=False).index).head(6).round(3).to_string())

def causal_estimates(X_m, t, y):
    ps = np.clip(LogisticRegression(max_iter=3000).fit(X_m, t).predict_proba(X_m)[:, 1], 0.02, 0.98)
    mu1 = LogisticRegression(max_iter=3000).fit(X_m[t == 1], y[t == 1]).predict_proba(X_m)[:, 1]
    mu0 = LogisticRegression(max_iter=3000).fit(X_m[t == 0], y[t == 0]).predict_proba(X_m)[:, 1]
    tau = mu1 - mu0

    naive = y[t == 1].mean() - y[t == 0].mean()
    ols_ate = LinearRegression().fit(np.column_stack([t, X_m]), y).coef_[0]
    gcomp_ate = tau.mean()
    w1, w0 = t / ps, (1 - t) / (1 - ps)
    ipw_ate = (w1 * y).sum() / w1.sum() - (w0 * y).sum() / w0.sum()
    aipw_ate = (tau + t * (y - mu1) / ps - (1 - t) * (y - mu0) / (1 - ps)).mean()

    lp = logit(ps)
    ti, ci = np.where(t == 1)[0], np.where(t == 0)[0]
    dist, j = NearestNeighbors(n_neighbors=1).fit(lp[ci].reshape(-1, 1)).kneighbors(lp[ti].reshape(-1, 1))
    ok = dist.ravel() <= 0.2 * lp.std()
    match_att = (y[ti][ok] - y[ci][j.ravel()[ok]]).mean()

    return {"Naive Difference": naive, "OLS Regression (ATE)": ols_ate, "G-Computation (ATE)": gcomp_ate,
            "IPW Propensity (ATE)": ipw_ate, "AIPW Doubly Robust (ATE)": aipw_ate, "PS 1:1 Matching (ATT)": match_att}, ps

pt_est, ps = causal_estimates(Z, T, Y)
rng = np.random.default_rng(RANDOM_STATE)
boot = {k: [] for k in pt_est}
for _ in range(100):
    i = rng.integers(0, len(d), len(d))
    r, _ = causal_estimates(Z[i], T[i], Y[i])
    for k in r: boot[k].append(r[k])

res_df = pd.DataFrame([
    {"Estimator": k, "Effect_on_Churn": pt_est[k], "95%_CI": f"[{np.percentile(boot[k], 2.5):+.4f}, {np.percentile(boot[k], 97.5):+.4f}]"}
    for k in pt_est
]).set_index("Estimator")
print("\nCausal Effect Estimates (TechSupport on Churn):\n", res_df.round(4).to_string())

ALL_FEATS = [c for c in raw.columns if c not in ("customerID", "Churn")]
idx_tr, idx_te = train_test_split(np.arange(len(d)), test_size=0.3, stratify=Y, random_state=RANDOM_STATE)
pred_rows = []
for label, cols in [("Predictive (All Features)", ALL_FEATS), ("Predictive (Pre-Treatment + T)", X_PRE + ["TechSupport"])]:
    nc = [c for c in cols if pd.api.types.is_numeric_dtype(d[c])]
    cc = [c for c in cols if c not in nc]
    pipe = Pipeline([
        ("prep", ColumnTransformer([("num", StandardScaler(), nc), ("cat", OneHotEncoder(drop="if_binary", sparse_output=False), cc)], sparse_threshold=0.0)),
        ("clf", HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, random_state=RANDOM_STATE))
    ]).fit(d.iloc[idx_tr][cols], Y[idx_tr])
    Xt1, Xt0 = d.iloc[idx_te][cols].copy(), d.iloc[idx_te][cols].copy()
    Xt1["TechSupport"], Xt0["TechSupport"] = "Yes", "No"
    flip = (pipe.predict_proba(Xt1)[:, 1] - pipe.predict_proba(Xt0)[:, 1]).mean()
    pred_rows.append({"Model_Scope": label, "Test_AUC": roc_auc_score(Y[idx_te], pipe.predict_proba(d.iloc[idx_te][cols])[:, 1]), "Implied_Flip_Effect": flip})

print("\nPredictive Model Comparison (Confounded / Post-Treatment Bias):\n", pd.DataFrame(pred_rows).set_index("Model_Scope").round(4).to_string())

smd_ipw = pd.Series(smd(Z, T, T / ps + (1 - T) / (1 - ps)), index=names)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
top = smd_raw.abs().sort_values(ascending=False).head(8).index[::-1]
axes[0].scatter(smd_raw.abs()[top], range(len(top)), label="Raw (Confounded)", color="crimson")
axes[0].scatter(smd_ipw.abs()[top], range(len(top)), label="IPW Weighted", color="steelblue")
axes[0].axvline(0.1, color="k", ls="--"); axes[0].set_yticks(range(len(top))); axes[0].set_yticklabels(top)
axes[0].set_title("Covariate Balance (Love Plot)"); axes[0].legend()

all_eff = pd.Series({**pt_est, "Pred Flip (All Feats)": pred_rows[0]["Implied_Flip_Effect"]})
all_eff[::-1].plot(kind="barh", ax=axes[1], color=["orange" if "Pred" in k else ("crimson" if "Naive" in k else "seagreen") for k in all_eff.index[::-1]])
axes[1].axvline(0, color="k"); axes[1].set_title("Naive vs Predictive vs Causal Effect")
plt.tight_layout(); plt.show()

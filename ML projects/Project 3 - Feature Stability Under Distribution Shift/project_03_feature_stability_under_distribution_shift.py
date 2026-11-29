# Problem 3: Feature Stability Under Distribution Shift (Telco Customer Churn)

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, brier_score_loss

RANDOM_STATE = 42
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv").drop(columns=["customerID"])
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})

y = df["Churn"].values
FEATURES = [c for c in df.columns if c != "Churn"]
NUM_COLS = df[FEATURES].select_dtypes(include=np.number).columns.tolist()
CAT_COLS = [c for c in FEATURES if c not in NUM_COLS]

df["signup_date"] = pd.Timestamp("2020-01-01") - pd.to_timedelta(df["tenure"] * 30.44, unit="D")
order = np.argsort(df["signup_date"].values, kind="stable")
n = len(df)
tr, va, te = order[:int(0.6 * n)], order[int(0.6 * n):int(0.8 * n)], order[int(0.8 * n):]

print(pd.DataFrame({
    "rows": [len(tr), len(va), len(te)],
    "tenure_range": [f"{df.iloc[i]['tenure'].min()}-{df.iloc[i]['tenure'].max()}" for i in (tr, va, te)],
    "churn_rate": [round(y[i].mean(), 3) for i in (tr, va, te)],
}, index=["Train (old)", "Valid-future", "Test-future"]))

MODELS = {
    "LogReg": lambda: LogisticRegression(max_iter=3000, random_state=RANDOM_STATE),
    "RandForest": lambda: RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
}
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

def build_pipe(model, cols):
    num, cat = [c for c in cols if c in NUM_COLS], [c for c in cols if c in CAT_COLS]
    trf = []
    if num: trf.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num))
    if cat: trf.append(("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False), cat))
    return Pipeline([("prep", ColumnTransformer(trf, sparse_threshold=0.0)), ("clf", model)])

def score(p, yt):
    return {"auc": roc_auc_score(yt, p), "pr_auc": average_precision_score(yt, p), "f1": f1_score(yt, (p >= 0.5).astype(int)), "brier": brier_score_loss(yt, p)}

def psi(a, b, is_cat):
    if is_cat:
        cats = sorted(set(a.unique()) | set(b.unique()))
        pa = a.value_counts(normalize=True).reindex(cats).fillna(0).clip(lower=1e-4).values
        pb = b.value_counts(normalize=True).reindex(cats).fillna(0).clip(lower=1e-4).values
    else:
        edges = np.unique(np.quantile(a, np.linspace(0, 1, 11)))
        edges[0], edges[-1] = -np.inf, np.inf
        pa = np.clip(np.histogram(a, edges)[0] / len(a), 1e-4, None)
        pb = np.clip(np.histogram(b, edges)[0] / len(b), 1e-4, None)
    return float(np.sum((pb - pa) * np.log(pb / pa)))

Xtr, Xva, Xte = df.iloc[tr][FEATURES], df.iloc[va][FEATURES], df.iloc[te][FEATURES]
drift_rows = []
for f in FEATURES:
    is_cat = f in CAT_COLS or df[f].nunique() <= 10
    p_val = stats.chi2_contingency(pd.crosstab(pd.concat([Xtr[f], Xva[f]]), np.r_[np.zeros(len(tr)), np.ones(len(va))]))[1] if is_cat else stats.ks_2samp(Xtr[f], Xva[f]).pvalue
    psi_v = psi(Xtr[f], Xva[f], is_cat)
    status = "UNSTABLE" if psi_v >= 0.25 else ("MODERATE" if psi_v >= 0.10 else "STABLE")
    drift_rows.append({"feature": f, "PSI": psi_v, "p_value": p_val, "status": status})

drift = pd.DataFrame(drift_rows).sort_values("PSI", ascending=False).reset_index(drop=True)
print("\nFeature Drift Table:\n", drift.round(4).to_string(index=False))

plt.figure(figsize=(8, 5))
plt.barh(drift["feature"][::-1], drift["PSI"][::-1], color=drift["status"].map({"UNSTABLE": "firebrick", "MODERATE": "orange", "STABLE": "seagreen"})[::-1])
plt.axvline(0.10, color="orange", ls="--"); plt.axvline(0.25, color="red", ls="--")
plt.title("Feature Drift (PSI: Train vs Valid-future)"); plt.tight_layout(); plt.show()

def adv_val(cols, Xa, Xb, imp=False):
    A = pd.concat([Xa[cols], Xb[cols]], ignore_index=True)
    dom = np.r_[np.zeros(len(Xa)), np.ones(len(Xb))]
    cat = [c for c in cols if c in CAT_COLS]
    if cat: A[cat] = OrdinalEncoder().fit_transform(A[cat])
    A = A.astype(float).fillna(A.median())
    Atr, Ate, dtr, dte = train_test_split(A, dom, test_size=0.3, stratify=dom, random_state=RANDOM_STATE)
    rf = RandomForestClassifier(n_estimators=150, max_depth=8, class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=-1).fit(Atr, dtr)
    auc = roc_auc_score(dte, rf.predict_proba(Ate)[:, 1])
    if not imp: return auc, None
    pi = permutation_importance(rf, Ate, dte, scoring="roc_auc", n_repeats=3, random_state=RANDOM_STATE, n_jobs=-1).importances_mean
    return auc, pd.Series(pi, index=cols).sort_values(ascending=False)

cur, path = list(FEATURES), []
while len(cur) > 3:
    auc, imp = adv_val(cur, Xtr, Xva, imp=True)
    val_aucs = [roc_auc_score(y[va], build_pipe(mk(), cur).fit(df.iloc[tr][cur], y[tr]).predict_proba(df.iloc[va][cur])[:, 1]) for mk in MODELS.values()]
    path.append({"step": len(path), "n_feat": len(cur), "adv_auc": auc, "val_auc": np.mean(val_aucs), "features": list(cur)})
    if auc <= 0.60: break
    cur.remove(imp.index[0])

path_df = pd.DataFrame(path)
print("\nAdversarial Elimination Path:\n", path_df.drop(columns="features").round(4).to_string(index=False))

best_step = max(path, key=lambda s: (round(s["val_auc"], 4), -s["n_feat"]))
candidate_sets = {
    "1. ALL features (baseline)": FEATURES,
    "2. Drop PSI >= 0.25 (STABLE+MOD)": drift.loc[drift["PSI"] < 0.25, "feature"].tolist(),
    "3. Drop PSI >= 0.10 (STRICT STABLE)": drift.loc[drift["PSI"] < 0.10, "feature"].tolist(),
    "4. Adversarial Stop (adv AUC <= 0.60)": path[-1]["features"],
    "5. Adversarial Best Validation": best_step["features"],
}

res_rows, probs = [], {}
for sname, cols in candidate_sets.items():
    if len(cols) < 2: continue
    adv_rem, _ = adv_val(cols, df.iloc[tr][cols], df.iloc[va][cols])
    for mname, mk in MODELS.items():
        cv_auc = cross_val_score(build_pipe(mk(), cols), df.iloc[tr][cols], y[tr], cv=skf, scoring="roc_auc").mean()
        pipe = build_pipe(mk(), cols).fit(df.iloc[tr][cols], y[tr])
        pt = pipe.predict_proba(df.iloc[te][cols])[:, 1]
        probs[(sname, mname)] = pt
        st = score(pt, y[te])
        res_rows.append({"feature_set": sname, "model": mname, "n_feat": len(cols), "rem_adv_auc": adv_rem, "in_time_auc": cv_auc, "test_auc": st["auc"], "gap": cv_auc - st["auc"], "test_f1": st["f1"]})

results = pd.DataFrame(res_rows)
print("\nRetraining Comparison:\n", results.round(4).to_string(index=False))

rng = np.random.default_rng(0)
for sname in candidate_sets:
    if sname == "1. ALL features (baseline)" or len(candidate_sets[sname]) < 2: continue
    for mname in MODELS:
        diffs = [roc_auc_score(y[te][i := rng.integers(0, len(te), len(te))], probs[(sname, mname)][i]) - roc_auc_score(y[te][i], probs[("1. ALL features (baseline)", mname)][i]) for _ in range(300) if len(np.unique(y[te][i])) > 1]
        print(f"Bootstrap dAUC [{sname} | {mname}]: {np.mean(diffs):+.4f} (95% CI: [{np.percentile(diffs, 2.5):+.4f}, {np.percentile(diffs, 97.5):+.4f}])")

results.pivot(index="feature_set", columns="model", values=["in_time_auc", "test_auc"]).plot(kind="bar", rot=20, title="In-Time vs Test-Future ROC-AUC")
plt.ylim(0.5, 0.95); plt.tight_layout(); plt.show()

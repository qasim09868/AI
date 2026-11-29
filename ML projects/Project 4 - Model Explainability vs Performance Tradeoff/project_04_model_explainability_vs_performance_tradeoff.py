# Problem 4: Model Explainability vs Performance Tradeoff (Telco Customer Churn)

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from scipy import stats

try:
    from xgboost import XGBClassifier
    HAS_XGB, BB_NAME = True, "XGBoost"
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier
    HAS_XGB, BB_NAME = False, "GradientBoosting"

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, accuracy_score, brier_score_loss

RANDOM_STATE = 42
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv").drop(columns=["customerID"])
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})

FEATURES = [c for c in df.columns if c != "Churn"]
NUM_COLS = df[FEATURES].select_dtypes(include=np.number).columns.tolist()
CAT_COLS = [c for c in FEATURES if c not in NUM_COLS]

X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(df[FEATURES], df["Churn"].values, test_size=0.2, stratify=df["Churn"].values, random_state=RANDOM_STATE)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_COLS),
    ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False), CAT_COLS),
], sparse_threshold=0.0)
Xtr, Xte = prep.fit_transform(X_tr_raw), prep.transform(X_te_raw)
enc_names = prep.get_feature_names_out()
GROUPS = np.array([n.split("__", 1)[1] if n.startswith("num__") else max([c for c in CAT_COLS if n.split("__", 1)[1].startswith(c + "_")], key=len) for n in enc_names])
group_mat = lambda M: np.column_stack([M[:, GROUPS == g].sum(axis=1) for g in FEATURES])

def make_bb(**kw):
    return XGBClassifier(eval_metric="logloss", tree_method="hist", n_jobs=-1, random_state=RANDOM_STATE, **kw) if HAS_XGB else GradientBoostingClassifier(random_state=RANDOM_STATE, **kw)

PARAM_DIST = {"n_estimators": [150, 300], "max_depth": [2, 3, 4, 5], "learning_rate": [0.03, 0.05, 0.1], "subsample": [0.8, 1.0]}
bb = RandomizedSearchCV(make_bb(), PARAM_DIST, n_iter=10, scoring="roc_auc", cv=3, random_state=RANDOM_STATE, n_jobs=1).fit(Xtr, y_tr).best_estimator_

def one_se(vals, fn):
    res = {v: (s.mean(), s.std(ddof=1) / np.sqrt(len(s))) for v in vals for s in [cross_val_score(fn(v), Xtr, y_tr, cv=skf, scoring="roc_auc")]}
    best = max(res, key=lambda v: res[v][0])
    return next(v for v in vals if res[v][0] >= res[best][0] - res[best][1])

C_star = one_se([0.005, 0.01, 0.03, 0.1, 0.3, 1.0], lambda c: LogisticRegression(penalty="l1", solver="liblinear", C=c, max_iter=2000, random_state=RANDOM_STATE))
D_star = one_se(range(1, 8), lambda d: DecisionTreeClassifier(max_depth=d, min_samples_leaf=30, random_state=RANDOM_STATE))

models = {
    f"Black-Box ({BB_NAME})": bb,
    "LR (L2 Full)": LogisticRegression(max_iter=3000, random_state=RANDOM_STATE).fit(Xtr, y_tr),
    f"LR (L1, C={C_star})": LogisticRegression(penalty="l1", solver="liblinear", C=C_star, max_iter=2000, random_state=RANDOM_STATE).fit(Xtr, y_tr),
    f"Decision Tree (d={D_star})": DecisionTreeClassifier(max_depth=D_star, min_samples_leaf=30, random_state=RANDOM_STATE).fit(Xtr, y_tr),
}
BB_KEY, LR2_KEY, LR1_KEY, DT_KEY = models.keys()
probs = {k: m.predict_proba(Xte)[:, 1] for k, m in models.items()}

rng = np.random.default_rng(0)
perf_rows = []
for k, p in probs.items():
    diffs = [0.0] if k == BB_KEY else [roc_auc_score(y_te[i := rng.integers(0, len(y_te), len(y_te))], p[i]) - roc_auc_score(y_te[i], probs[BB_KEY][i]) for _ in range(500)]
    perf_rows.append({
        "Model": k, "ROC-AUC": roc_auc_score(y_te, p), "PR-AUC": average_precision_score(y_te, p),
        "F1": f1_score(y_te, p >= 0.5), "Brier": brier_score_loss(y_te, p),
        "dAUC vs BB": np.mean(diffs), "95% CI": f"[{np.percentile(diffs, 2.5):+.4f}, {np.percentile(diffs, 97.5):+.4f}]"
    })
perf = pd.DataFrame(perf_rows).set_index("Model")
print("Performance & Tradeoff Table:\n", perf.round(4).to_string())

sv = shap.TreeExplainer(bb).shap_values(Xte)
sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if np.asarray(sv).ndim == 3 else np.asarray(sv))
shap_imp = pd.Series(np.abs(group_mat(sv)).mean(axis=0), index=FEATURES)

pi_res = permutation_importance(Pipeline([("prep", prep), ("clf", bb)]), X_te_raw, y_te, scoring="roc_auc", n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1)
perm_imp = pd.Series(pi_res.importances_mean, index=FEATURES)

order_ = shap_imp.sort_values(ascending=False).index
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
shap_imp[order_][:10][::-1].plot(kind="barh", ax=axes[0], color="steelblue", title="SHAP Importance (Mean |SHAP|)")
perm_imp[order_][:10][::-1].plot(kind="barh", ax=axes[1], color="darkorange", title="Permutation Importance (AUC Drop)")
plt.tight_layout(); plt.show()
print(f"\nSHAP vs Permutation Spearman Rank Correlation: {stats.spearmanr(shap_imp, perm_imp)[0]:.3f}")

lr1, dt = models[LR1_KEY], models[DT_KEY]
nz = pd.Series(lr1.coef_[0], index=enc_names)
print("\nTop L1-LR Odds Ratios:\n", pd.DataFrame({"Coef": nz[nz != 0], "Odds_Ratio": np.exp(nz[nz != 0])}).reindex(nz[nz != 0].abs().sort_values(ascending=False).index).head(10).round(3))
print("\nDecision Tree Rules:\n", export_text(dt, feature_names=list(enc_names)))

plt.figure(figsize=(14, 6))
plot_tree(dt, feature_names=list(enc_names), class_names=["Stay", "Churn"], filled=True, fontsize=8)
plt.title(f"Interpretable Decision Tree (Depth {D_star})"); plt.tight_layout(); plt.show()

bb_leaves = int((bb.get_booster().trees_to_dataframe()["Feature"] == "Leaf").sum()) if HAS_XGB else int(sum(t.tree_.n_leaves for t in bb.estimators_.ravel()))
complexity = {BB_KEY: bb_leaves, LR2_KEY: int(models[LR2_KEY].coef_.size), LR1_KEY: int((lr1.coef_ != 0).sum()), DT_KEY: int(dt.get_n_leaves())}
mu_tr = Xtr.mean(axis=0)
rank_vecs = {
    BB_KEY: shap_imp,
    LR2_KEY: pd.Series(np.abs(group_mat((Xte - mu_tr) * models[LR2_KEY].coef_[0])).mean(axis=0), index=FEATURES),
    LR1_KEY: pd.Series(np.abs(group_mat((Xte - mu_tr) * lr1.coef_[0])).mean(axis=0), index=FEATURES),
    DT_KEY: pd.Series([dt.feature_importances_[GROUPS == g].sum() for g in FEATURES], index=FEATURES),
}

summary = pd.DataFrame({
    "Test AUC": perf["ROC-AUC"],
    "AUC Loss vs BB": perf["dAUC vs BB"],
    "Complexity (Leaves/Coefs)": pd.Series(complexity),
    "Pred Fidelity w/ BB": {k: ((probs[k] >= 0.5) == (probs[BB_KEY] >= 0.5)).mean() for k in models},
    "Rank Corr w/ BB-SHAP": {k: stats.spearmanr(rank_vecs[k], shap_imp)[0] for k in models},
})
print("\nExplainability vs Performance Scorecard:\n", summary.round(4).to_string())

plt.figure(figsize=(7, 4))
plt.scatter(summary["Complexity (Leaves/Coefs)"], summary["Test AUC"], s=100, color="crimson")
for idx, r in summary.iterrows():
    plt.annotate(idx, (r["Complexity (Leaves/Coefs)"], r["Test AUC"]), xytext=(5, 5), textcoords="offset points", fontsize=8)
plt.xscale("log"); plt.xlabel("Complexity (Log Scale)"); plt.ylabel("Test ROC-AUC")
plt.title("Explainability vs Performance Tradeoff"); plt.grid(alpha=0.3); plt.tight_layout(); plt.show()

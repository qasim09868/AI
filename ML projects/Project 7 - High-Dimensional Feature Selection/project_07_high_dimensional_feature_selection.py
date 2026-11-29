# Problem 7: High-Dimensional Feature Selection (Telco Customer Churn)

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.datasets import make_classification
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

RANDOM_STATE = 42
rng = np.random.default_rng(RANDOM_STATE)

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv").drop(columns=["customerID"]).sample(n=500, random_state=RANDOM_STATE).reset_index(drop=True)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
y = df["Churn"].map({"No": 0, "Yes": 1}).values
X_base = df.drop(columns=["Churn"])

num_cols = X_base.select_dtypes(include=np.number).columns.tolist()
cat_cols = [c for c in X_base.columns if c not in num_cols]
prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False), cat_cols),
], sparse_threshold=0.0)
X_real = prep.fit_transform(X_base)

X_syn, _ = make_classification(n_samples=500, n_features=10000 - X_real.shape[1], n_informative=15, n_redundant=10, random_state=RANDOM_STATE)
X_syn = StandardScaler().fit_transform(X_syn)
X = np.hstack([X_real, X_syn])
feat_names = [f"real_{c}" for c in prep.get_feature_names_out()] + [f"hd_{i}" for i in range(X_syn.shape[1])]
print(f"Dataset Shape: {X.shape} (Samples={X.shape[0]}, Features={X.shape[1]})")

K = 25
def select_features(X_tr, y_tr, method, k=K):
    if method == "ANOVA_F":
        return np.argsort(f_classif(X_tr, y_tr)[0])[::-1][:k]
    if method == "Mutual_Info":
        return np.argsort(mutual_info_classif(X_tr, y_tr, random_state=RANDOM_STATE))[::-1][:k]
    if method == "L1_Lasso":
        lr = LogisticRegression(penalty="l1", solver="liblinear", C=0.25, max_iter=2000, random_state=RANDOM_STATE).fit(X_tr, y_tr)
        return np.argsort(np.abs(lr.coef_[0]))[::-1][:k]

METHODS = ["ANOVA_F", "Mutual_Info", "L1_Lasso"]
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

def jaccard_stability(subsets):
    scores = [len(set(subsets[i]) & set(subsets[j])) / len(set(subsets[i]) | set(subsets[j]))
              for i in range(len(subsets)) for j in range(i + 1, len(subsets))]
    return float(np.mean(scores))

results = []
boot_subsets = {m: [] for m in METHODS}
for b in range(8):
    idx = rng.choice(len(X), size=int(0.8 * len(X)), replace=False)
    for m in METHODS:
        boot_subsets[m].append(select_features(X[idx], y[idx], m))

for m in METHODS:
    aucs_lr, aucs_rf = [], []
    for tr, va in skf.split(X, y):
        sel = select_features(X[tr], y[tr], m)
        aucs_lr.append(cross_val_score(LogisticRegression(max_iter=2000, random_state=RANDOM_STATE), X[:, sel], y, cv=[(tr, va)], scoring="roc_auc")[0])
        aucs_rf.append(cross_val_score(RandomForestClassifier(n_estimators=150, random_state=RANDOM_STATE, n_jobs=-1), X[:, sel], y, cv=[(tr, va)], scoring="roc_auc")[0])
    results.append({
        "Method": m,
        "Jaccard_Stability": jaccard_stability(boot_subsets[m]),
        "CV_AUC_LogReg": np.mean(aucs_lr),
        "CV_AUC_RandForest": np.mean(aucs_rf),
    })

base_lr = cross_val_score(LogisticRegression(max_iter=2000, random_state=RANDOM_STATE), X, y, cv=skf, scoring="roc_auc").mean()
base_rf = cross_val_score(RandomForestClassifier(n_estimators=150, random_state=RANDOM_STATE, n_jobs=-1), X, y, cv=skf, scoring="roc_auc").mean()
results.append({"Method": "ALL_10000_Features", "Jaccard_Stability": 1.0, "CV_AUC_LogReg": base_lr, "CV_AUC_RandForest": base_rf})

res_df = pd.DataFrame(results).set_index("Method")
print("\nFeature Selection Comparison (p=10,000, n=500, top k=25):\n", res_df.round(4).to_string())

f_vals, p_vals = f_classif(X, y)
order = np.argsort(p_vals)
bh_p = np.minimum.accumulate((p_vals[order] * len(p_vals) / np.arange(1, len(p_vals) + 1))[::-1])[::-1]
final_idx = select_features(X, y, "ANOVA_F", k=15)
stat_df = pd.DataFrame({
    "Feature": [feat_names[i] for i in final_idx],
    "F_Score": f_vals[final_idx],
    "Raw_p_value": p_vals[final_idx],
    "FDR_BH_p_value": [bh_p[np.where(order == i)[0][0]] for i in final_idx],
})
print("\nStatistical Justification for Final Selected Subset (Top 15 ANOVA-F):\n", stat_df.round(5).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
res_df[["CV_AUC_LogReg", "CV_AUC_RandForest"]].plot(kind="bar", ax=axes[0], rot=20, title="5-Fold CV ROC-AUC (10,000 vs Top 25)")
axes[0].set_ylim(0.5, 0.95)
res_df.loc[METHODS, "Jaccard_Stability"].plot(kind="bar", ax=axes[1], color="teal", rot=20, title="Selection Stability (Jaccard Index)")
axes[1].set_ylim(0, 1.0)
plt.tight_layout(); plt.show()

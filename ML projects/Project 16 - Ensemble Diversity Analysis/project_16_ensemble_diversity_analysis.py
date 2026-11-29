# Problem 16: Ensemble Diversity Analysis (Telco Customer Churn)

import warnings
warnings.filterwarnings("ignore")

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import squareform
from scipy.special import logit
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier, AdaBoostClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

RANDOM_STATE = 42
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv").drop(columns=["customerID"])
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})

FEATURES = [c for c in df.columns if c != "Churn"]
NUM_COLS = df[FEATURES].select_dtypes(include=np.number).columns.tolist()
CAT_COLS = [c for c in FEATURES if c not in NUM_COLS]
y_all = df["Churn"].values

i_tr, i_rest = train_test_split(np.arange(len(df)), test_size=0.4, stratify=y_all, random_state=RANDOM_STATE)
i_va, i_te = train_test_split(i_rest, test_size=0.5, stratify=y_all[i_rest], random_state=RANDOM_STATE)
X_tr, X_va, X_te = (df.iloc[i][FEATURES].reset_index(drop=True) for i in (i_tr, i_va, i_te))
y_tr, y_va, y_te = y_all[i_tr], y_all[i_va], y_all[i_te]

def make_prep():
    return ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False), CAT_COLS),
    ], sparse_threshold=0.0)

POOL = {
    "LogReg-L2": LogisticRegression(C=1.0, max_iter=3000),
    "LogReg-L1": LogisticRegression(penalty="l1", solver="liblinear", C=0.1, max_iter=3000),
    "LDA": LinearDiscriminantAnalysis(),
    "GaussianNB": GaussianNB(),
    "KNN-25": KNeighborsClassifier(n_neighbors=25),
    "SVM-RBF": SVC(C=1.0, probability=True, random_state=RANDOM_STATE),
    "Tree-d4": DecisionTreeClassifier(max_depth=4, min_samples_leaf=30, random_state=RANDOM_STATE),
    "RandForest-300": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=RANDOM_STATE),
    "ExtraTrees-300": ExtraTreesClassifier(n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=RANDOM_STATE),
    "GradBoost": GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=RANDOM_STATE),
    "HistGB": HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, random_state=RANDOM_STATE),
    "AdaBoost": AdaBoostClassifier(n_estimators=100, learning_rate=0.5, random_state=RANDOM_STATE),
    "MLP": MLPClassifier(hidden_layer_sizes=(32,), alpha=1e-2, max_iter=500, early_stopping=True, random_state=RANDOM_STATE),
}
NAMES = list(POOL)
M = len(NAMES)

P_va, P_te, infer_ms = np.zeros((len(y_va), M)), np.zeros((len(y_te), M)), {}
for j, (name, clf) in enumerate(POOL.items()):
    pipe = Pipeline([("prep", make_prep()), ("clf", clf)]).fit(X_tr, y_tr)
    P_va[:, j] = pipe.predict_proba(X_va)[:, 1]
    t0 = time.perf_counter()
    P_te[:, j] = pipe.predict_proba(X_te)[:, 1]
    infer_ms[name] = (time.perf_counter() - t0) / len(X_te) * 1e6

P_va, P_te = np.clip(P_va, 1e-6, 1 - 1e-6), np.clip(P_te, 1e-6, 1 - 1e-6)
val_auc = np.array([roc_auc_score(y_va, P_va[:, j]) for j in range(M)])
resid_corr = np.corrcoef((y_va[:, None] - P_va).T)

dist = np.clip(1 - resid_corr, 0, None)
np.fill_diagonal(dist, 0)
Z = linkage(squareform(dist, checks=False), method="average")
labels = fcluster(Z, t=0.05, criterion="distance")
SET_CLUSTER = sorted([max(np.where(labels == c)[0], key=lambda j: val_auc[j]) for c in np.unique(labels)])

rem, SET_FWD, cur = list(range(M)), [], np.zeros(len(y_va))
for _ in range(5):
    best = max(rem, key=lambda j: roc_auc_score(y_va, (cur + P_va[:, j]) / (len(SET_FWD) + 1)))
    cur += P_va[:, best]; SET_FWD.append(best); rem.remove(best)

logit_f = lambda P: logit(np.clip(P, 1e-4, 1 - 1e-4))
stack_l1 = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegressionCV(Cs=10, cv=5, penalty="l1", solver="liblinear", scoring="roc_auc", max_iter=3000))]).fit(logit_f(P_va), y_va)
SET_STACK = [j for j, w in enumerate(stack_l1.named_steps["lr"].coef_[0]) if abs(w) > 1e-6]

best_idx = int(np.argmax(val_auc))
ensembles = {
    f"1. Best Single ({NAMES[best_idx]})": ([best_idx], P_te[:, best_idx]),
    f"2. Full Ensemble (All {M})": (list(range(M)), P_te.mean(axis=1)),
    f"3. Cluster-Pruned ({len(SET_CLUSTER)} models)": (SET_CLUSTER, P_te[:, SET_CLUSTER].mean(axis=1)),
    f"4. Greedy Forward ({len(SET_FWD)} models)": (SET_FWD, P_te[:, SET_FWD].mean(axis=1)),
    f"5. L1-Stacking ({len(SET_STACK)} active)": (SET_STACK, stack_l1.predict_proba(logit_f(P_te))[:, 1]),
}

rows = []
for name, (idx_list, p_pred) in ensembles.items():
    sub_corr = resid_corr[np.ix_(idx_list, idx_list)]
    avg_corr = (sub_corr.sum() - len(idx_list)) / (len(idx_list) * (len(idx_list) - 1)) if len(idx_list) > 1 else np.nan
    rows.append({
        "Ensemble": name, "Models_Kept": len(idx_list),
        "Test_AUC": roc_auc_score(y_te, p_pred), "Test_PR_AUC": average_precision_score(y_te, p_pred),
        "Test_Brier": brier_score_loss(y_te, p_pred), "Avg_Error_Corr": avg_corr,
        "Infer_ms_per_1k": sum(infer_ms[NAMES[j]] for j in idx_list)
    })

res = pd.DataFrame(rows).set_index("Ensemble")
print("Ensemble Pruning & Performance Comparison:\n", res.round(4).to_string())
print("\nKept Diverse Models (Cluster-Pruned):", [NAMES[j] for j in SET_CLUSTER])
print("Kept Models (Greedy Forward):", [NAMES[j] for j in SET_FWD])

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
sns.heatmap(pd.DataFrame(resid_corr, NAMES, NAMES), cmap="viridis", ax=axes[0], cbar=True)
axes[0].set_title("Pairwise Error Correlation")
dendrogram(Z, labels=NAMES, leaf_rotation=75, color_threshold=0.05, ax=axes[1])
axes[1].axhline(0.05, color="red", ls="--"); axes[1].set_title("Hierarchical Clustering (1 - Error Corr)")
axes[2].scatter(res["Infer_ms_per_1k"], res["Test_AUC"], s=90, color="crimson")
for idx, r in res.iterrows():
    axes[2].annotate(idx.split(".")[1].strip(), (r["Infer_ms_per_1k"], r["Test_AUC"]), xytext=(5, 4), textcoords="offset points", fontsize=8)
axes[2].set_xlabel("Inference Time (ms / 1k rows)"); axes[2].set_ylabel("Test ROC-AUC"); axes[2].set_title("Accuracy vs Latency After Pruning")
plt.tight_layout(); plt.show()

# Problem 17: Dimensionality Reduction for Visualization (Telco Customer Churn)

import warnings
warnings.filterwarnings("ignore")

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.spatial.distance import pdist
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.metrics import roc_auc_score, silhouette_score

try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

RANDOM_STATE = 42
raw = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv").drop(columns=["customerID"])
raw["TotalCharges"] = pd.to_numeric(raw["TotalCharges"], errors="coerce").fillna(0.0)
raw["Churn"] = raw["Churn"].map({"No": 0, "Yes": 1})

idx, _ = train_test_split(np.arange(len(raw)), train_size=2500, stratify=raw["Churn"].values, random_state=RANDOM_STATE)
sample = raw.iloc[np.sort(idx)].reset_index(drop=True)
y = sample["Churn"].values

NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
CAT_COLS = [c for c in sample.columns if c not in NUM_COLS + ["Churn"]]
X = ColumnTransformer([("num", StandardScaler(), NUM_COLS), ("cat", OneHotEncoder(drop="if_binary", sparse_output=False), CAT_COLS)], sparse_threshold=0.0).fit_transform(sample[NUM_COLS + CAT_COLS])

EMB, TIME = {}, {}
for name, fn in [
    ("PCA", lambda: PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(X)),
    ("t-SNE (perp=15)", lambda: TSNE(n_components=2, perplexity=15, init="pca", learning_rate="auto", random_state=RANDOM_STATE).fit_transform(X)),
    ("t-SNE (perp=40)", lambda: TSNE(n_components=2, perplexity=40, init="pca", learning_rate="auto", random_state=RANDOM_STATE).fit_transform(X)),
] + ([("UMAP (nn=15)", lambda: umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=RANDOM_STATE).fit_transform(X)),
      ("UMAP (nn=40)", lambda: umap.UMAP(n_neighbors=40, min_dist=0.3, random_state=RANDOM_STATE).fit_transform(X))] if HAS_UMAP else []):
    t0 = time.perf_counter()
    EMB[name] = fn()
    TIME[name] = time.perf_counter() - t0

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
pair_idx = np.random.default_rng(0).choice(len(X), min(len(X), 1200), replace=False)
D_high = pdist(X[pair_idx])

def eval_emb(E, t_sec=0.0):
    p_knn = cross_val_predict(KNeighborsClassifier(n_neighbors=15), E, y, cv=skf, method="predict_proba")[:, 1]
    ind = NearestNeighbors(n_neighbors=16).fit(E).kneighbors(E, return_distance=False)[:, 1:]
    return {
        "kNN_AUC": roc_auc_score(y, p_knn),
        "Silhouette": silhouette_score(E, y, sample_size=1500, random_state=RANDOM_STATE),
        "kNN_Purity": float((y[ind] == y[:, None]).mean()),
        "Trustworthiness (Local)": trustworthiness(X, E, n_neighbors=15),
        "Global_Dist_Corr": stats.spearmanr(D_high, pdist(E[pair_idx]))[0],
        "Runtime_s": t_sec,
    }

rows = [{"Method": "Original High-D (45D)", **eval_emb(X, 0.0)}] + [{"Method": nm, **eval_emb(E, TIME[nm])} for nm, E in EMB.items()]
res = pd.DataFrame(rows).set_index("Method")
print("Class Separability & Fidelity Comparison:\n", res.round(4).to_string())

pca_full = PCA(random_state=RANDOM_STATE).fit(X)
print(f"\nPCA 2-Component Explained Variance: {pca_full.explained_variance_ratio_[:2].sum():.2%} (Information Loss: {1 - pca_full.explained_variance_ratio_[:2].sum():.2%})")

fig, axes = plt.subplots(1, len(EMB), figsize=(4.5 * len(EMB), 4.2))
for ax, (nm, E) in zip(np.atleast_1d(axes), EMB.items()):
    ax.scatter(E[y == 0, 0], E[y == 0, 1], s=5, alpha=0.35, c="steelblue", label="Stay")
    ax.scatter(E[y == 1, 0], E[y == 1, 1], s=6, alpha=0.55, c="crimson", label="Churn")
    ax.set_title(f"{nm}\nAUC={res.loc[nm, 'kNN_AUC']:.3f} | Trust={res.loc[nm, 'Trustworthiness (Local)']:.3f}")
    ax.set_xticks([]); ax.set_yticks([])
np.atleast_1d(axes)[0].legend(markerscale=3)
plt.tight_layout(); plt.show()

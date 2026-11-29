# Problem 15: Model Robustness to Noise Injection (Telco Customer Churn)

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_predict
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss

RANDOM_STATE = 42
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv").drop(columns=["customerID"])
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})

FEATURES = [c for c in df.columns if c != "Churn"]
NUM_COLS = df[FEATURES].select_dtypes(include=np.number).columns.tolist()
CAT_COLS = [c for c in FEATURES if c not in NUM_COLS]
y_all = df["Churn"].values

i_tr, i_te = train_test_split(np.arange(len(df)), test_size=0.25, stratify=y_all, random_state=RANDOM_STATE)
X_tr, X_te = df.iloc[i_tr][FEATURES].reset_index(drop=True), df.iloc[i_te][FEATURES].reset_index(drop=True)
y_tr, y_te = y_all[i_tr], y_all[i_te]

NOISE_NUM = ["tenure", "MonthlyCharges", "TotalCharges"]
NOISE_CAT = [c for c in FEATURES if c not in NOISE_NUM]
STDS = {c: float(X_tr[c].std()) for c in NOISE_NUM}
UNIQ = {c: list(pd.unique(X_tr[c])) for c in NOISE_CAT}

def add_feature_noise(X, lam, p, rng, only=None):
    Xn, n = X.copy(), len(X)
    for c in NOISE_NUM:
        if lam > 0 and (only is None or c in only):
            Xn[c] = np.clip(Xn[c].values + rng.normal(0, lam * STDS[c], n), 0, None)
    for c in NOISE_CAT:
        if p > 0 and (only is None or c in only):
            mask = rng.random(n) < p
            if mask.any():
                vals = UNIQ[c]
                idx = pd.Index(vals).get_indexer(Xn.loc[mask, c])
                col = Xn[c].astype(object).copy()
                col[mask] = np.array(vals, dtype=object)[(idx + rng.integers(1, len(vals), mask.sum())) % len(vals)]
                Xn[c] = col.astype(X[c].dtype)
    return Xn

def build(kind, reg=False):
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False), CAT_COLS),
    ], sparse_threshold=0.0)
    if kind == "LogReg":
        clf = LogisticRegression(max_iter=3000, C=0.03 if reg else 1.0)
    elif kind == "RandForest":
        clf = RandomForestClassifier(n_estimators=150, min_samples_leaf=20 if reg else 1, n_jobs=-1, random_state=RANDOM_STATE)
    else:
        clf = HistGradientBoostingClassifier(max_iter=80 if reg else 200, learning_rate=0.05 if reg else 0.1, l2_regularization=5.0 if reg else 0.0, min_samples_leaf=60 if reg else 20, random_state=RANDOM_STATE)
    return Pipeline([("prep", prep), ("clf", clf)])

KINDS = ["LogReg", "RandForest", "HistGB"]
base = {k: build(k, reg=False).fit(X_tr, y_tr) for k in KINDS}

LEVELS = [(0.0, 0.0), (0.25, 0.10), (0.5, 0.20), (1.0, 0.40), (2.0, 0.60)]
rng = np.random.default_rng(RANDOM_STATE)
feat_rows = []
for li, (lam, p) in enumerate(LEVELS):
    for r in range(4 if li > 0 else 1):
        Xn = X_te if li == 0 else add_feature_noise(X_te, lam, p, rng)
        for k in KINDS:
            prob = base[k].predict_proba(Xn)[:, 1]
            feat_rows.append({"Level": f"L{li} ({lam},{p})", "Model": k, "AUC": roc_auc_score(y_te, prob), "Brier": brier_score_loss(y_te, prob)})

feat_df = pd.DataFrame(feat_rows).groupby(["Level", "Model"])[["AUC", "Brier"]].mean().unstack()
print("1. Feature Noise Degradation (Test ROC-AUC & Brier):\n", feat_df.round(4).to_string())

ETAS = [0.0, 0.1, 0.2, 0.3]
lbl_rows = []
for eta in ETAS:
    yn = np.where(rng.random(len(y_tr)) < eta, 1 - y_tr, y_tr) if eta > 0 else y_tr
    for k in KINDS:
        prob = build(k, reg=False).fit(X_tr, yn).predict_proba(X_te)[:, 1]
        lbl_rows.append({"Flip_Rate": eta, "Model": k, "AUC": roc_auc_score(y_te, prob)})
print("\n2. Label Noise Degradation (Test ROC-AUC on Clean Test):\n", pd.DataFrame(lbl_rows).pivot(index="Flip_Rate", columns="Model", values="AUC").round(4).to_string())

sens_rows = []
for f in FEATURES:
    row = {"Feature": f}
    for k in KINDS:
        auc0 = roc_auc_score(y_te, base[k].predict_proba(X_te)[:, 1])
        drops = [auc0 - roc_auc_score(y_te, base[k].predict_proba(add_feature_noise(X_te, 0.5, 0.25, rng, only=[f]))[:, 1]) for _ in range(4)]
        row[k] = np.mean(drops)
    sens_rows.append(row)
sens_df = pd.DataFrame(sens_rows).set_index("Feature")
sens_df["Mean_Drop"] = sens_df.mean(axis=1)
sens_df = sens_df.sort_values("Mean_Drop", ascending=False)
print("\n3. Top Sensitive Features (AUC Drop under Moderate Noise):\n", sens_df.head(8).round(4).to_string())

X_aug = pd.concat([X_tr, add_feature_noise(X_tr, 0.25, 0.10, rng), add_feature_noise(X_tr, 0.5, 0.20, rng)], ignore_index=True)
y_aug = np.tile(y_tr, 3)

imp_rows = []
for k in KINDS:
    variants = {
        "Baseline": base[k],
        "Regularized": build(k, reg=True).fit(X_tr, y_tr),
        "Noise_Augmented": build(k, reg=False).fit(X_aug, y_aug),
        "Reg + Augmented": build(k, reg=True).fit(X_aug, y_aug),
    }
    for vname, mod in variants.items():
        clean_auc = roc_auc_score(y_te, mod.predict_proba(X_te)[:, 1])
        noisy_auc = np.mean([roc_auc_score(y_te, mod.predict_proba(add_feature_noise(X_te, 0.5, 0.20, rng))[:, 1]) for _ in range(4)])
        imp_rows.append({"Model": k, "Variant": vname, "Clean_AUC": clean_auc, "Noisy_L2_AUC": noisy_auc, "Robustness_Ratio": noisy_auc / clean_auc})

imp_df = pd.DataFrame(imp_rows)
print("\n4. Robustness Improvement (Regularization & Augmentation):\n", imp_df.set_index(["Model", "Variant"]).round(4).to_string())

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
feat_df["AUC"].plot(marker="o", ax=axes[0], title="AUC vs Feature Noise Level"); axes[0].tick_params(axis="x", rotation=20)
sns.heatmap(sens_df[KINDS].head(8), annot=True, fmt=".3f", cmap="YlOrRd", ax=axes[1]); axes[1].set_title("Top Sensitive Features (AUC Drop)")
sns.barplot(data=imp_df, x="Model", y="Noisy_L2_AUC", hue="Variant", ax=axes[2]); axes[2].set_ylim(0.65, 0.88); axes[2].set_title("Noisy Test AUC: Defense Comparison")
plt.tight_layout(); plt.show()

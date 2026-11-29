# Problem 1: Data Leakage Detection Lab (Telco Customer Churn)

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder, TargetEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

RANDOM_STATE = 42
rng = np.random.default_rng(RANDOM_STATE)

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv").drop(columns=["customerID"])
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})
y = df["Churn"].values

BASE_COLS = [c for c in df.columns if c != "Churn"]
NUM_COLS = df[BASE_COLS].select_dtypes(include=np.number).columns.tolist()
CAT_COLS = [c for c in BASE_COLS if c not in NUM_COLS]

df["signup_date"] = pd.Timestamp("2020-01-01") - pd.to_timedelta(df["tenure"] * 30.44, unit="D")
df["plan_code"] = "PLAN_" + df["MonthlyCharges"].round(2).astype(str)
df["retention_call_flag"] = np.where(rng.random(len(df)) < 0.08, 1 - y, y)

def get_split(kind="random", test_size=0.2):
    idx = np.arange(len(df))
    if kind == "random":
        return map(np.sort, train_test_split(idx, test_size=test_size, stratify=y, random_state=RANDOM_STATE))
    order = np.argsort(df["signup_date"].values, kind="stable")
    cut = int(len(df) * (1 - test_size))
    return np.sort(order[:cut]), np.sort(order[cut:])

def get_models():
    return {
        "LogReg": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "RandForest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
    }

def make_prep(include_te=False):
    trf = [
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False), CAT_COLS),
    ]
    if include_te:
        trf.append(("te", TargetEncoder(target_type="binary", cv=5, random_state=RANDOM_STATE), ["plan_code"]))
    return ColumnTransformer(trf, sparse_threshold=0.0)

def score(model, X_te, y_te):
    p = model.predict_proba(X_te)[:, 1]
    return {"roc_auc": roc_auc_score(y_te, p), "pr_auc": average_precision_score(y_te, p), "f1": f1_score(y_te, (p >= 0.5).astype(int))}

def run_exp(label, preproc_leak=False, te_leak=False, post_leak=False, split="random", target=None):
    t = y if target is None else target
    tr, te = get_split(split)
    prep = make_prep().fit(df[BASE_COLS] if preproc_leak else df.iloc[tr][BASE_COLS])
    Xtr, Xte = prep.transform(df.iloc[tr][BASE_COLS]), prep.transform(df.iloc[te][BASE_COLS])

    if te_leak:
        enc = pd.Series(t).groupby(df["plan_code"].values).transform("mean").values
        f_tr, f_te = enc[tr], enc[te]
    else:
        te_enc = TargetEncoder(target_type="binary", cv=5, random_state=RANDOM_STATE)
        f_tr = te_enc.fit_transform(df.iloc[tr][["plan_code"]], t[tr]).ravel()
        f_te = te_enc.transform(df.iloc[te][["plan_code"]]).ravel()

    Xtr, Xte = np.column_stack([Xtr, f_tr]), np.column_stack([Xte, f_te])
    if post_leak:
        flag = df["retention_call_flag"].values
        Xtr, Xte = np.column_stack([Xtr, flag[tr]]), np.column_stack([Xte, flag[te]])

    return [{"experiment": label, "model": n, **score(m.fit(Xtr, t[tr]), Xte, t[te])} for n, m in get_models().items()]

scan = df[BASE_COLS + ["plan_code", "retention_call_flag"]].copy()
scan["plan_code_te_leaky"] = pd.Series(y).groupby(df["plan_code"].values).transform("mean").values
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
auc_scan = {}
for c in scan.columns:
    col = scan[[c]].copy()
    if not pd.api.types.is_numeric_dtype(col[c]):
        col[c] = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit_transform(col).ravel()
    col[c] = col[c].fillna(col[c].median())
    auc_scan[c] = cross_val_score(DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, random_state=RANDOM_STATE), col, y, cv=skf, scoring="roc_auc").mean()

auc_scan = pd.Series(auc_scan).sort_values(ascending=False)
print("Suspicious features (AUC > 0.80):\n", auc_scan[auc_scan > 0.80].round(4))
auc_scan.head(8).iloc[::-1].plot(kind="barh", title="Single-Feature CV AUC Scan")
plt.axvline(0.80, color="red", ls="--"); plt.tight_layout(); plt.show()

y_shuf = rng.permutation(y)
canary = pd.DataFrame(run_exp("Leaky", te_leak=True, target=y_shuf) + run_exp("Clean", target=y_shuf))
canary["verdict"] = np.where(canary["roc_auc"] > 0.55, "LEAK DETECTED", "OK")
print("\nLabel-shuffle canary:\n", canary[["experiment", "model", "roc_auc", "verdict"]].round(4).to_string(index=False))

tr_r, te_r = get_split("random")
tr_t, te_t = get_split("time")
h = pd.util.hash_pandas_object(df[BASE_COLS], index=False).values
print(f"\nDuplicate overlap: {sum(x in set(h[tr_r]) for x in h[te_r])}/{len(te_r)}")
print(f"Temporal leakage - Random: {(df['signup_date'].values[te_r] < df['signup_date'].values[tr_r].max()).mean():.2%}, Time: {(df['signup_date'].values[te_t] < df['signup_date'].values[tr_t].max()).mean():.2%}")

exps = [
    ("0. Clean (AFTER)", {}),
    ("1. + Preproc leak", {"preproc_leak": True}),
    ("2. + Target-enc leak", {"te_leak": True}),
    ("3. + Post-outcome leak", {"post_leak": True}),
    ("4. ALL leaks (BEFORE)", {"preproc_leak": True, "te_leak": True, "post_leak": True}),
]
ablation = pd.DataFrame([r for lbl, kw in exps for r in run_exp(lbl, **kw)])
print("\nAblation Results:\n", ablation.pivot_table(index="experiment", columns="model", values=["roc_auc", "pr_auc", "f1"]).round(4))

FEATURE_COLS = BASE_COLS + ["plan_code"]
for name, m in get_models().items():
    clean_pipe = Pipeline([("prep", make_prep(include_te=True)), ("clf", m)]).fit(df.iloc[tr_t][FEATURE_COLS], y[tr_t])
    print(f"Clean Time-Holdout [{name}]:", {k: round(v, 4) for k, v in score(clean_pipe, df.iloc[te_t][FEATURE_COLS], y[te_t]).items()})

before = ablation[ablation["experiment"].str.startswith("4.")].set_index("model")[["roc_auc", "pr_auc", "f1"]]
after = ablation[ablation["experiment"].str.startswith("0.")].set_index("model")[["roc_auc", "pr_auc", "f1"]]
print("\nQuantified Inflation (BEFORE - AFTER):\n", (before - after).round(4))

pd.concat({"BEFORE (leaky)": before["roc_auc"], "AFTER (clean)": after["roc_auc"]}, axis=1).plot(kind="bar", rot=0, title="ROC-AUC: Before vs After Fix")
plt.ylim(0.5, 1.02); plt.tight_layout(); plt.show()

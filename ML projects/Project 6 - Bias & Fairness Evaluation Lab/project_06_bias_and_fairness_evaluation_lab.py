# Problem 6: Bias & Fairness Evaluation Lab (Telco Customer Churn)

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score

try:
    from fairlearn.reductions import ExponentiatedGradient, EqualizedOdds
    HAS_FAIRLEARN = True
except ImportError:
    HAS_FAIRLEARN = False

RANDOM_STATE = 42
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv").drop(columns=["customerID"])
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
df["Retained"] = (df["Churn"] == "No").astype(int)
df.drop(columns=["Churn"], inplace=True)

FEATURES = [c for c in df.columns if c != "Retained"]
NUM_COLS = df[FEATURES].select_dtypes(include=np.number).columns.tolist()
CAT_COLS = [c for c in FEATURES if c not in NUM_COLS]
y_all = df["Retained"].values

CASES = {
    "SeniorCitizen": ((df["SeniorCitizen"] == 1).astype(int).values, {0: "Non-Senior", 1: "Senior"}),
    "gender": ((df["gender"] == "Female").astype(int).values, {0: "Male", 1: "Female"}),
}

def make_prep(cols):
    num, cat = [c for c in cols if c in NUM_COLS], [c for c in cols if c in CAT_COLS]
    tr = []
    if num: tr.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num))
    if cat: tr.append(("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False), cat))
    return ColumnTransformer(tr, sparse_threshold=0.0)

def make_pipe(cols):
    return Pipeline([("prep", make_prep(cols)), ("clf", LogisticRegression(max_iter=3000, random_state=RANDOM_STATE))])

def best_thr(y, p):
    grid = np.arange(0.05, 0.96, 0.01)
    return float(grid[np.argmax([balanced_accuracy_score(y, p >= t) for t in grid])])

def eval_fairness(y, yh, s):
    r = {g: {"app": yh[s == g].mean(), "tpr": yh[(s == g) & (y == 1)].mean(), "fpr": yh[(s == g) & (y == 0)].mean()} for g in (0, 1)}
    dp_diff = r[1]["app"] - r[0]["app"]
    di_ratio = r[1]["app"] / max(r[0]["app"], 1e-9)
    eo_gap = max(abs(r[1]["tpr"] - r[0]["tpr"]), abs(r[1]["fpr"] - r[0]["fpr"]))
    return {"DP_diff": dp_diff, "DI_ratio": di_ratio, "TPR_diff": r[1]["tpr"] - r[0]["tpr"], "FPR_diff": r[1]["fpr"] - r[0]["fpr"], "EO_gap": eo_gap}

def run_case(sens_name):
    s_all, labels = CASES[sens_name]
    print(f"\n{'='*65}\nSENSITIVE ATTRIBUTE: {sens_name} (Protected: {labels[1]})\n{'='*65}")
    strat = y_all * 2 + s_all
    tr, rest = train_test_split(np.arange(len(df)), test_size=0.4, stratify=strat, random_state=RANDOM_STATE)
    va, te = train_test_split(rest, test_size=0.5, stratify=strat[rest], random_state=RANDOM_STATE)
    cols_un = [c for c in FEATURES if c != sens_name]

    ct = pd.crosstab(s_all, y_all)
    v = np.sqrt(stats.chi2_contingency(ct, correction=False)[0] / len(df))
    print(f"Base Retained Rates -> {labels[0]}: {y_all[s_all==0].mean():.3f} | {labels[1]}: {y_all[s_all==1].mean():.3f} (Cramer V={v:.3f})")

    rec_auc = cross_val_score(make_pipe(cols_un), df.iloc[tr][cols_un], s_all[tr], cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE), scoring="roc_auc").mean()
    print(f"Proxy Reconstructibility AUC from other features: {rec_auc:.3f}")

    p_aw = make_pipe(FEATURES).fit(df.iloc[tr][FEATURES], y_all[tr])
    pv0, pt0 = p_aw.predict_proba(df.iloc[va][FEATURES])[:, 1], p_aw.predict_proba(df.iloc[te][FEATURES])[:, 1]
    t0 = best_thr(y_all[va], pv0)
    base_bacc = balanced_accuracy_score(y_all[va], pv0 >= t0)
    strats = {"S0 Baseline (Aware)": ((pt0 >= t0).astype(int), pt0)}

    p_un = make_pipe(cols_un).fit(df.iloc[tr][cols_un], y_all[tr])
    pv1, pt1 = p_un.predict_proba(df.iloc[va][cols_un])[:, 1], p_un.predict_proba(df.iloc[te][cols_un])[:, 1]
    strats["S1 Unawareness"] = ((pt1 >= best_thr(y_all[va], pv1)).astype(int), pt1)

    w = np.array([(np.mean(s_all[tr] == sv) * np.mean(y_all[tr] == yv)) / max(np.mean((s_all[tr] == sv) & (y_all[tr] == yv)), 1e-12) for sv, yv in zip(s_all[tr], y_all[tr])])
    p_rw = make_pipe(FEATURES).fit(df.iloc[tr][FEATURES], y_all[tr], clf__sample_weight=w)
    pv2, pt2 = p_rw.predict_proba(df.iloc[va][FEATURES])[:, 1], p_rw.predict_proba(df.iloc[te][FEATURES])[:, 1]
    strats["S2 Reweighing"] = ((pt2 >= best_thr(y_all[va], pv2)).astype(int), pt2)

    t_dp = {g: np.quantile(pv0[s_all[va] == g], 1 - (pv0 >= t0).mean()) for g in (0, 1)}
    strats["S3 Post-Proc DP"] = ((pt0 >= np.where(s_all[te] == 1, t_dp[1], t_dp[0])).astype(int), pt0)

    grid = np.arange(0.05, 0.96, 0.025)
    best_eo = min(((t_a, t_b) for t_a in grid for t_b in grid
                   if balanced_accuracy_score(y_all[va], pv0 >= np.where(s_all[va] == 1, t_b, t_a)) >= 0.95 * base_bacc),
                  key=lambda tb: eval_fairness(y_all[va], (pv0 >= np.where(s_all[va] == 1, tb[1], tb[0])).astype(int), s_all[va])["EO_gap"])
    strats["S4 Post-Proc EO"] = ((pt0 >= np.where(s_all[te] == 1, best_eo[1], best_eo[0])).astype(int), pt0)

    if HAS_FAIRLEARN:
        prep_fl = make_prep(cols_un)
        eg = ExponentiatedGradient(LogisticRegression(max_iter=3000, random_state=RANDOM_STATE), constraints=EqualizedOdds(difference_bound=0.02))
        eg.fit(prep_fl.fit_transform(df.iloc[tr][cols_un]), y_all[tr], sensitive_features=s_all[tr])
        strats["S5 Fairlearn EO"] = (eg.predict(prep_fl.transform(df.iloc[te][cols_un]), random_state=RANDOM_STATE).astype(int), None)

    rows = []
    for name, (yh, pp) in strats.items():
        rows.append({"Strategy": name, "AUC": roc_auc_score(y_all[te], pp) if pp is not None else np.nan,
                     "Bal_Acc": balanced_accuracy_score(y_all[te], yh), **eval_fairness(y_all[te], yh, s_all[te])})
    res = pd.DataFrame(rows).set_index("Strategy")
    print("\nMitigation Comparison (Test Set):\n", res.round(4).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    res[["DP_diff", "EO_gap"]].abs().plot(kind="bar", ax=axes[0], rot=25, title=f"{sens_name}: Fairness Gaps (Lower=Better)")
    axes[1].scatter(res["EO_gap"], res["Bal_Acc"], s=80, color="crimson")
    for idx, r in res.iterrows():
        axes[1].annotate(idx.split()[0], (r["EO_gap"], r["Bal_Acc"]), xytext=(5, 3), textcoords="offset points", fontsize=8)
    axes[1].set_xlabel("EO Gap"); axes[1].set_ylabel("Balanced Accuracy"); axes[1].set_title(f"{sens_name}: Fairness vs Accuracy")
    plt.tight_layout(); plt.show()

run_case("SeniorCitizen")
run_case("gender")

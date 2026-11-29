import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, brier_score_loss,
                             confusion_matrix, classification_report)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})
df.drop(columns=["customerID"], inplace=True)

print(f"Shape: {df.shape} | Churn rate: {df['Churn'].mean():.2%}")
df["Churn"].value_counts().plot(kind="bar", title="Churn distribution")
plt.show()

X, y = df.drop(columns=["Churn"]), df["Churn"]
num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = X.select_dtypes(include=["object"]).columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

def make_preprocessor(scale=True):
    num_steps = [("imp", SimpleImputer(strategy="median"))] + ([("scl", StandardScaler())] if scale else [])
    return ColumnTransformer([
        ("num", Pipeline(num_steps), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), cat_cols),
    ])

def evaluate(model, X_te, y_te, threshold=0.5, name="model"):
    proba = model.predict_proba(X_te)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {
        "model": name, "accuracy": accuracy_score(y_te, pred),
        "precision": precision_score(y_te, pred, zero_division=0),
        "recall": recall_score(y_te, pred), "f1": f1_score(y_te, pred),
        "roc_auc": roc_auc_score(y_te, proba),
        "pr_auc": average_precision_score(y_te, proba),
        "brier": brier_score_loss(y_te, proba),
    }

models = {
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "RandomForest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
}

fitted, results = {}, []
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

for name, clf in models.items():
    pipe = Pipeline([("prep", make_preprocessor()), ("clf", clf)]).fit(X_train, y_train)
    fitted[name] = pipe
    results.append(evaluate(pipe, X_test, y_test, name=name))
    scores = cross_val_score(pipe, X_train, y_train, cv=skf, scoring="roc_auc")
    print(f"{name} CV AUC: {scores.mean():.4f} +/- {scores.std():.4f}")

print(pd.DataFrame(results).set_index("model").round(4))

pred = fitted["LogisticRegression"].predict(X_test)
sns.heatmap(confusion_matrix(y_test, pred), annot=True, fmt="d", cmap="Blues")
plt.title("Baseline Confusion Matrix")
plt.show()
print(classification_report(y_test, pred))

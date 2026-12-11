from pathlib import Path
import hashlib
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_SEED = 42
ARTIFACTS_DIR = Path("artifacts")
ARTIFACTS_DIR.mkdir(exist_ok=True)

data = fetch_openml("credit-g", version=1, as_frame=True)
df = data.frame.copy()

y = (df["class"].astype(str) == "good").astype(int)

sensitive_cols = [c for c in ["personal_status", "age", "foreign_worker"] if c in df.columns]
sensitive_df = df[sensitive_cols].copy()

drop_cols = ["class"] + sensitive_cols
X = df.drop(columns=[c for c in drop_cols if c in df.columns])

cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
num_cols = [c for c in X.columns if c not in cat_cols]

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipe, num_cols),
    ("cat", categorical_pipe, cat_cols),
])

X_train, X_test, y_train, y_test, sens_train, sens_test = train_test_split(
    X, y, sensitive_df, test_size=0.30, random_state=RANDOM_SEED, stratify=y
)

clf = Pipeline([
    ("prep", preprocessor),
    ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)),
])

clf.fit(X_train, y_train)

y_proba = clf.predict_proba(X_test)[:, 1]
y_pred = (y_proba >= 0.5).astype(int)

auc = roc_auc_score(y_test, y_proba)
acc = accuracy_score(y_test, y_pred)
approval_rate = float(np.mean(y_pred))

defaults = {}
options = {}
for col in num_cols:
    defaults[col] = float(X_train[col].median())
for col in cat_cols:
    vals = sorted(X_train[col].dropna().astype(str).unique().tolist())
    options[col] = vals
    mode_val = X_train[col].mode(dropna=True)
    defaults[col] = str(mode_val.iloc[0]) if len(mode_val) > 0 else (vals[0] if vals else "")

model_version = "lr-" + hashlib.sha256(f"{RANDOM_SEED}-{auc:.4f}".encode()).hexdigest()[:8]

model_bundle = {
    "pipeline": clf,
    "model_version": model_version,
    "feature_cols": list(X.columns),
    "num_cols": num_cols,
    "cat_cols": cat_cols,
    "defaults": defaults,
    "options": options,
}

holdout_bundle = {
    "X_test": X_test.reset_index(drop=True),
    "y_test": y_test.reset_index(drop=True),
    "y_proba": y_proba,
    "sensitive_test": sens_test.reset_index(drop=True),
}

joblib.dump(model_bundle, ARTIFACTS_DIR / "model.joblib")
joblib.dump(holdout_bundle, ARTIFACTS_DIR / "holdout.joblib")

print(f"Model version: {model_version}")
print(f"Holdout AUC: {auc:.4f}")
print(f"Holdout Accuracy: {acc:.4f}")
print(f"Holdout Approval Rate (threshold=0.50): {approval_rate:.4f}")
print(f"Saved: {ARTIFACTS_DIR / 'model.joblib'}")
print(f"Saved: {ARTIFACTS_DIR / 'holdout.joblib'}")

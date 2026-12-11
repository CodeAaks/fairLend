import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def run_proxy_check() -> dict:
    df = fetch_openml(name="credit-g", version=1, as_frame=True).frame

    targets = {
        "sex_is_female": df["personal_status"].astype(str).str.startswith("female").astype(int),
        "age_under_25": (pd.to_numeric(df["age"], errors="coerce") < 25).astype(int),
    }

    drop_cols = [c for c in ["class", "personal_status", "age", "foreign_worker"] if c in df.columns]
    X = df.drop(columns=drop_cols)

    cat_cols = X.select_dtypes(include=["category", "object"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]

    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}

    for target_name, y_target in targets.items():
        clf = Pipeline([
            ("pre", pre),
            ("clf", LogisticRegression(max_iter=2000)),
        ])
        aucs = cross_val_score(clf, X, y_target, cv=cv, scoring="roc_auc")
        accs = cross_val_score(clf, X, y_target, cv=cv, scoring="accuracy")
        majority_acc = float(max(y_target.mean(), 1.0 - y_target.mean()))

        results[target_name] = {
            "roc_auc_mean": round(float(aucs.mean()), 3),
            "roc_auc_std": round(float(aucs.std()), 3),
            "accuracy_mean": round(float(accs.mean()), 3),
            "majority_baseline_acc": round(majority_acc, 3),
            "lift_over_baseline": round(float(accs.mean()) - majority_acc, 3),
        }

    return results


if __name__ == "__main__":
    out = run_proxy_check()
    for k, v in out.items():
        print(f"{k}: {v}")
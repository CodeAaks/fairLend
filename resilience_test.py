from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

ARTIFACTS_PATH = Path("artifacts") / "model.joblib"
OUT_CSV = Path("results Fairlend") / "resilience_results.csv"


def _fill_missing(df: pd.DataFrame, defaults: dict) -> pd.DataFrame:
    """Graceful fallback to training defaults when incoming fields are missing/NaN."""
    out = df.copy()
    for col, default_val in defaults.items():
        if col in out.columns:
            out[col] = out[col].where(out[col].notna(), default_val)
    return out


def run_resilience_tests() -> pd.DataFrame:
    bundle = joblib.load(ARTIFACTS_PATH)
    pipeline = bundle["pipeline"]
    feature_cols = bundle["feature_cols"]
    num_cols = bundle["num_cols"]
    cat_cols = bundle["cat_cols"]
    defaults = bundle["defaults"]

    df = fetch_openml(name="credit-g", version=1, as_frame=True).frame
    y = (df["class"] == "good").astype(int).to_numpy()
    X = df[feature_cols].copy()

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    X_test = X_test.reset_index(drop=True)

    rng = np.random.default_rng(42)
    scenarios = {}

    # 1. Clean baseline
    scenarios["1_clean_baseline"] = (X_test.copy(), y_test)

    # 2. Missing data (20% of cells masked out -> recovered via default fallback)
    X_missing = X_test.astype(object).copy()
    mask = rng.random(X_missing.shape) < 0.20
    X_missing = X_missing.mask(mask, np.nan)
    X_missing_recovered = _fill_missing(X_missing, defaults)
    for col in num_cols:
        X_missing_recovered[col] = pd.to_numeric(X_missing_recovered[col], errors="coerce").fillna(defaults[col])
    scenarios["2_missing_20pct_with_fallback"] = (X_missing_recovered, y_test)

    # 3. Noisy inputs (±25% numeric jitter + 10% categorical label noise)
    X_noisy = X_test.copy()
    for col in num_cols:
        vals = pd.to_numeric(X_noisy[col], errors="coerce").to_numpy(dtype=float)
        jitter = rng.normal(1.0, 0.25, size=len(vals))
        X_noisy[col] = np.maximum(1.0, np.round(vals * jitter))
    for col in cat_cols:
        vals = X_noisy[col].astype(str).to_numpy()
        unique_cats = list(pd.Series(vals).dropna().unique())
        flip_mask = rng.random(len(vals)) < 0.10
        if len(unique_cats) > 1:
            vals[flip_mask] = rng.choice(unique_cats, size=int(flip_mask.sum()))
        X_noisy[col] = vals
    scenarios["3_noisy_inputs_25pct"] = (X_noisy, y_test)

    # 4. Data / covariate shift (higher loan amounts + longer durations)
    X_shift = X_test.copy()
    if "credit_amount" in X_shift.columns:
        X_shift["credit_amount"] = pd.to_numeric(X_shift["credit_amount"]) * 1.60
    if "duration" in X_shift.columns:
        X_shift["duration"] = np.round(pd.to_numeric(X_shift["duration"]) * 1.35)
    scenarios["4_covariate_shift_larger_loans"] = (X_shift, y_test)

    records = []
    for name, (X_eval, y_eval) in scenarios.items():
        probs = pipeline.predict_proba(X_eval)[:, 1]
        preds = (probs >= 0.50).astype(int)
        records.append({
            "scenario": name,
            "n_samples": len(y_eval),
            "roc_auc": round(float(roc_auc_score(y_eval, probs)), 3),
            "accuracy": round(float(accuracy_score(y_eval, preds)), 3),
            "approval_rate": round(float(preds.mean()), 3),
            "mean_probability": round(float(probs.mean()), 3),
        })

    res_df = pd.DataFrame(records)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(OUT_CSV, index=False)
    return res_df


if __name__ == "__main__":
    results = run_resilience_tests()
    print(results.to_string(index=False))
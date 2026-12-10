from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap

ARTIFACTS_PATH = Path("artifacts") / "model.joblib"

FEATURE_LABELS = {
    "duration": "loan duration",
    "credit_amount": "loan amount",
    "installment_commitment": "installment burden",
    "residence_since": "years at current address",
    "existing_credits": "number of existing credits",
    "num_dependents": "number of dependents",
    "checking_status": "checking account balance",
    "credit_history": "past credit history",
    "purpose": "loan purpose",
    "savings_status": "savings account balance",
    "employment": "employment length",
    "personal_status": "personal status",
    "other_parties": "other debtors or guarantors",
    "property_magnitude": "property or assets",
    "other_payment_plans": "other installment plans",
    "housing": "housing situation",
    "job": "job category",
    "own_telephone": "registered telephone",
    "foreign_worker": "foreign worker status",
}

CATEGORY_LABELS = {
    "checking_status": {
        "<0": "negative or overdrawn (< 0)",
        "0<=X<200": "low (0 to 200)",
        ">=200": "high (200 or more)",
        "no checking": "no checking account",
    },
    "savings_status": {
        "<100": "under 100",
        "100<=X<500": "100 to 499",
        "500<=X<1000": "500 to 999",
        ">=1000": "1,000 or more",
        "no known savings": "no recorded savings",
    },
    "credit_history": {
        "no credits/all paid": "no prior credits or all prior credits paid on time",
        "all paid": "all prior credits paid on time (dataset label: all paid)",
        "existing paid": "existing credits paid on time so far",
        "delayed previously": "some past payment delays",
        "critical/other existing credit": "critical account or other existing credit",
    },
}


def load_model_bundle(path: Path = ARTIFACTS_PATH) -> dict:
    return joblib.load(path)


def _format_feature_name(raw_feature: str, cat_cols: list[str]) -> tuple[str, str | None]:
    # Strip ColumnTransformer prefixes like "num__" or "cat__"
    cleaned = raw_feature
    if "__" in cleaned:
        cleaned = cleaned.split("__", 1)[1]

    for col in sorted(cat_cols, key=len, reverse=True):
        prefix = f"{col}_"
        if cleaned.startswith(prefix):
            val = cleaned[len(prefix):]
            return col, val

    return cleaned, None


def _humanize_value(col: str, val: str | None, raw_input: dict) -> str:
    if val is not None:
        col_map = CATEGORY_LABELS.get(col, {})
        if val in col_map:
            return col_map[val]
        return val.replace("_", " ")

    raw_val = raw_input.get(col)
    if isinstance(raw_val, float):
        return f"{raw_val:g}"
    return str(raw_val)


def explain_applicant(applicant: dict, bundle: dict | None = None, top_k: int = 5) -> dict:
    if bundle is None:
        bundle = load_model_bundle()

    pipeline = bundle["pipeline"]
    feature_cols = bundle["feature_cols"]
    cat_cols = bundle["cat_cols"]
    defaults = bundle["defaults"]

    row = {col: applicant.get(col, defaults.get(col)) for col in feature_cols}
    X_df = pd.DataFrame([row], columns=feature_cols)

    proba_good = float(pipeline.predict_proba(X_df)[:, 1][0])

    prep = pipeline.named_steps["prep"]
    model = pipeline.named_steps["model"]
    X_trans = prep.transform(X_df)

    if hasattr(X_trans, "toarray"):
        X_dense = X_trans.toarray()
    else:
        X_dense = np.asarray(X_trans)

    try:
        feature_names = list(prep.get_feature_names_out())
    except Exception:
        feature_names = [f"f_{i}" for i in range(X_dense.shape[1])]

    # Compute log-odds contributions via SHAP LinearExplainer, with coef fallback
    try:
        background = np.zeros((1, X_dense.shape[1]))
        explainer = shap.LinearExplainer(model, background)
        shap_vals = np.asarray(explainer.shap_values(X_dense))[0]
    except Exception:
        coefs = np.asarray(model.coef_)[0]
        shap_vals = coefs * X_dense[0]

    items = []
    for raw_name, impact in zip(feature_names, shap_vals):
        impact_val = float(impact)
        col, cat_val = _format_feature_name(raw_name, cat_cols)
        label = FEATURE_LABELS.get(col, col.replace("_", " "))
        display_val = _humanize_value(col, cat_val, row)

        if abs(impact_val) < 1e-6:
            continue

        if impact_val > 0:
            sentence = f"{label.capitalize()} ({display_val}) helps repayment likelihood."
        else:
            sentence = f"{label.capitalize()} ({display_val}) lowers repayment likelihood."

        items.append({
            "feature": col,
            "label": label,
            "value": display_val,
            "impact": impact_val,
            "direction": "helps" if impact_val > 0 else "lowers",
            "sentence": sentence,
        })

    items.sort(key=lambda x: abs(x["impact"]), reverse=True)

    helping = [x for x in items if x["impact"] > 0][:top_k]
    hurting = [x for x in items if x["impact"] < 0][:top_k]

    return {
        "repayment_probability": proba_good,
        "top_reasons": items[:top_k],
        "helping_factors": helping,
        "lowering_factors": hurting,
    }


if __name__ == "__main__":
    b = load_model_bundle()
    sample = dict(b["defaults"])
    sample["duration"] = 36
    sample["credit_amount"] = 8500
    result = explain_applicant(sample, b, top_k=5)
    print(f"Repayment probability: {result['repayment_probability']:.2%}")
    print("Top reasons:")
    for r in result["top_reasons"]:
        print(f"  - {r['sentence']} (impact: {r['impact']:+.3f})")

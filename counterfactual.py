from pathlib import Path
import joblib
import pandas as pd

ARTIFACTS_PATH = Path("artifacts") / "model.joblib"

# Only test mutable loan/financial variables; never mutate demographic/proxy attributes
MUTABLE_NUM_COLS = ["duration", "credit_amount", "installment_commitment"]
MUTABLE_CAT_COLS = ["savings_status", "checking_status", "other_payment_plans"]

TIER_ORDER = {
    "savings_status": [
        "no known savings",
        "<100",
        "100<=X<500",
        "500<=X<1000",
        ">=1000",
    ],
    "checking_status": [
        "no checking",
        "<0",
        "0<=X<200",
        ">=200",
    ],
    "other_payment_plans": [
        "bank",
        "stores",
        "none",
    ],
}


def load_model_bundle(path: Path = ARTIFACTS_PATH) -> dict:
    return joblib.load(path)


def _predict_proba(applicant: dict, bundle: dict) -> float:
    feature_cols = bundle["feature_cols"]
    defaults = bundle["defaults"]
    pipeline = bundle["pipeline"]
    row = {col: applicant.get(col, defaults.get(col)) for col in feature_cols}
    df = pd.DataFrame([row], columns=feature_cols)
    return float(pipeline.predict_proba(df)[:, 1][0])


def find_counterfactuals(
    applicant: dict,
    threshold: float = 0.50,
    bundle: dict | None = None,
    max_suggestions: int = 3,
) -> dict:
    if bundle is None:
        bundle = load_model_bundle()

    defaults = bundle["defaults"]
    options = bundle["options"]
    base_state = {col: applicant.get(col, defaults.get(col)) for col in bundle["feature_cols"]}
    base_proba = _predict_proba(base_state, bundle)
    currently_approved = base_proba >= threshold

    suggestions = []

    # 1. Try reducing loan duration (months) in steps
    if "duration" in base_state and "duration" in bundle["num_cols"]:
        cur_dur = float(base_state["duration"])
        for step_pct in [0.15, 0.25, 0.40, 0.50, 0.65]:
            new_dur = max(4.0, round(cur_dur * (1.0 - step_pct)))
            if new_dur < cur_dur:
                cand = dict(base_state)
                cand["duration"] = new_dur
                new_proba = _predict_proba(cand, bundle)
                if new_proba >= threshold:
                    suggestions.append({
                        "feature": "duration",
                        "from": f"{cur_dur:g} months",
                        "to": f"{new_dur:g} months",
                        "new_probability": new_proba,
                        "summary": f"Shorten loan duration from {cur_dur:g} months to {new_dur:g} months (repayment probability: {new_proba:.1%}).",
                    })
                    break

    # 2. Try reducing loan amount in steps
    if "credit_amount" in base_state and "credit_amount" in bundle["num_cols"]:
        cur_amt = float(base_state["credit_amount"])
        for step_pct in [0.15, 0.25, 0.40, 0.50, 0.65]:
            new_amt = max(250.0, round(cur_amt * (1.0 - step_pct), -1))
            if new_amt < cur_amt:
                cand = dict(base_state)
                cand["credit_amount"] = new_amt
                new_proba = _predict_proba(cand, bundle)
                if new_proba >= threshold:
                    suggestions.append({
                        "feature": "credit_amount",
                        "from": f"{cur_amt:g}",
                        "to": f"{new_amt:g}",
                        "new_probability": new_proba,
                        "summary": f"Lower loan amount from {cur_amt:g} to {new_amt:g} (repayment probability: {new_proba:.1%}).",
                    })
                    break

    # 3. Try stepping up ordered categorical tiers
    for col in MUTABLE_CAT_COLS:
        if col not in base_state or col not in bundle["cat_cols"]:
            continue
        cur_val = str(base_state[col])
        ordered = TIER_ORDER.get(col)
        if ordered and cur_val in ordered:
            idx = ordered.index(cur_val)
            for next_val in ordered[idx + 1:]:
                if next_val in options.get(col, [next_val]):
                    cand = dict(base_state)
                    cand[col] = next_val
                    new_proba = _predict_proba(cand, bundle)
                    if new_proba >= threshold:
                        suggestions.append({
                            "feature": col,
                            "from": cur_val,
                            "to": next_val,
                            "new_probability": new_proba,
                            "summary": f"Change {col.replace('_', ' ')} from '{cur_val}' to '{next_val}' (repayment probability: {new_proba:.1%}).",
                        })
                        break

    return {
        "base_probability": base_proba,
        "threshold": threshold,
        "currently_approved": currently_approved,
        "suggestions": suggestions[:max_suggestions],
    }


if __name__ == "__main__":
    b = load_model_bundle()
    # Test an applicant likely to be below a 0.70 threshold
    test_app = dict(b["defaults"])
    test_app["duration"] = 48
    test_app["credit_amount"] = 12000
    test_app["savings_status"] = "<100"

    res = find_counterfactuals(test_app, threshold=0.70, bundle=b)
    print(f"Base probability: {res['base_probability']:.2%} | Threshold: {res['threshold']:.0%}")
    print(f"Approved at threshold: {res['currently_approved']}")
    for s in res["suggestions"]:
        print(f"  - {s['summary']}")

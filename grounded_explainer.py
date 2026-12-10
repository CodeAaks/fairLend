import json
from pathlib import Path

FEATURE_LABELS_EN = {
    "duration": "loan duration",
    "credit_amount": "loan amount",
    "installment_commitment": "installment burden",
    "residence_since": "years at current residence",
    "existing_credits": "existing loans",
    "num_dependents": "number of dependents",
    "checking_status": "checking account balance",
    "credit_history": "credit history",
    "purpose": "loan purpose",
    "savings_status": "savings account balance",
    "employment": "employment duration",
    "housing": "housing status",
    "job": "employment type",
    "other_payment_plans": "other payment plans",
    "property_magnitude": "property / collateral",
    "own_telephone": "registered telephone",
}

FEATURE_LABELS_HI = {
    "duration": "लोन की अवधि",
    "credit_amount": "लोन की राशि",
    "installment_commitment": "किस्त का बोझ",
    "residence_since": "वर्तमान पते पर रहने की अवधि",
    "existing_credits": "मौजूदा लोन की संख्या",
    "num_dependents": "आश्रितों की संख्या",
    "checking_status": "चालू खाता (checking account) स्थिति",
    "credit_history": "पिछला क्रेडिट इतिहास",
    "purpose": "लोन का उद्देश्य",
    "savings_status": "बचत खाता (savings account) स्थिति",
    "employment": "नौकरी की अवधि",
    "housing": "आवास स्थिति",
    "job": "रोजगार श्रेणी",
    "other_payment_plans": "अन्य भुगतान योजनाएं",
    "property_magnitude": "संपत्ति / जमानत",
    "own_telephone": "पंजीकृत टेलीफोन",
}


def _format_reason_en(reason: dict) -> str:
    if reason.get("sentence"):
        return str(reason["sentence"])
    feat = reason.get("feature", "")
    label = FEATURE_LABELS_EN.get(feat, feat.replace("_", " "))
    val = reason.get("value", "")
    direction = reason.get("direction", "helps")
    effect = "increases repayment likelihood" if direction == "helps" else "lowers repayment likelihood"
    return f"{label.capitalize()} ({val}) {effect}." if val != "" else f"{label.capitalize()} {effect}."


def _format_reason_hi(reason: dict) -> str:
    feat = reason.get("feature", "")
    label_hi = FEATURE_LABELS_HI.get(feat, feat.replace("_", " "))
    val = reason.get("value", "")
    direction = reason.get("direction", "helps")
    effect_hi = (
        "लोन चुकाने की संभावना बढ़ाता है"
        if direction == "helps"
        else "लोन चुकाने की संभावना कम करता है"
    )
    return f"{label_hi} ({val}) {effect_hi}।" if val != "" else f"{label_hi} {effect_hi}।"


def _format_cf_en(cf: dict) -> str:
    if cf.get("summary"):
        return str(cf["summary"])
    feat = cf.get("feature", "")
    label = FEATURE_LABELS_EN.get(feat, feat.replace("_", " "))
    old_v = cf.get("from", "")
    new_v = cf.get("to", "")
    new_p = float(cf.get("new_probability", 0.0))
    return f"Change {label} from '{old_v}' to '{new_v}' (repayment probability: {new_p:.1%})."


def _format_cf_hi(cf: dict) -> str:
    feat = cf.get("feature", "")
    label_hi = FEATURE_LABELS_HI.get(feat, feat.replace("_", " "))
    old_v = cf.get("from", "")
    new_v = cf.get("to", "")
    new_p = float(cf.get("new_probability", 0.0))
    return (
        f"यदि {label_hi} को '{old_v}' से बदलकर '{new_v}' किया जाए, "
        f"तो लोन चुकाने की अनुमानित संभावना {new_p:.1%} हो सकती है।"
    )


def explain_decision(decision_record: dict, lang: str = "en") -> dict:
    """
    Produces a grounded explanation in English ('en') or Hindi ('hi')
    strictly from an already-computed decision_record.
    """
    approved = bool(decision_record.get("approved", False))
    prob = float(decision_record.get("repayment_probability", 0.0))
    threshold = float(decision_record.get("threshold", 0.50))
    reasons = decision_record.get("top_reasons", [])
    suggestions = decision_record.get("suggestions", decision_record.get("counterfactuals", []))

    if lang.lower().startswith("hi"):
        status_hi = "स्वीकृत (Approved)" if approved else "अस्वीकृत (Not Approved)"
        headline = (
            f"निर्णय: {status_hi} | अनुमानित चुकौती संभावना: {prob:.1%} (न्यूनतम सीमा: {threshold:.0%})"
        )
        reason_lines = [_format_reason_hi(r) for r in reasons]
        cf_lines = [_format_cf_hi(c) for c in suggestions] if not approved else []
        note = "यह विवरण केवल मॉडल द्वारा गणना किए गए परिणामों पर आधारित है।"
        return {
            "language": "hi",
            "headline": headline,
            "reasons": reason_lines,
            "counterfactuals": cf_lines,
            "grounding_note": note,
        }

    status_en = "Approved" if approved else "Not Approved"
    headline = (
        f"Decision: {status_en} | Estimated repayment probability: {prob:.1%} (threshold: {threshold:.0%})"
    )
    reason_lines = [_format_reason_en(r) for r in reasons]
    cf_lines = [_format_cf_en(c) for c in suggestions] if not approved else []
    note = "Grounded strictly in the scoring model's stored outputs and counterfactual checks."
    return {
        "language": "en",
        "headline": headline,
        "reasons": reason_lines,
        "counterfactuals": cf_lines,
        "grounding_note": note,
    }


def answer_audit_question(question: str, audit_records: list[dict]) -> str:
    """
    Answers reviewer questions strictly from saved audit records without inventing data.
    """
    if not audit_records:
        return "No saved audit records found yet. Score an application first to generate audit logs."

    q = question.lower().strip()
    total = len(audit_records)
    approved_count = sum(1 for r in audit_records if bool(r.get("approved")))
    rejected_count = total - approved_count

    if any(k in q for k in ["how many", "total", "count"]):
        return f"Audit log summary: {total} total decisions ({approved_count} approved, {rejected_count} not approved)."

    if any(k in q for k in ["approval rate", "rate", "percentage"]):
        rate = (approved_count / total) * 100.0
        return f"Approval rate across {total} logged decisions: {rate:.1f}% ({approved_count}/{total})."

    latest = audit_records[-1]
    prob = float(latest.get("repayment_probability", 0.0))
    status = "Approved" if latest.get("approved") else "Not Approved"
    reasons = latest.get("top_reasons", [])
    reason_text = ""
    if reasons:
        top_two = [_format_reason_en(r) for r in reasons[:2]]
        reason_text = " Top factors: " + " ".join(top_two)
    return f"Latest logged decision: {status} ({prob:.1%} repayment probability).{reason_text}"


if __name__ == "__main__":
    sample_record = {
        "approved": False,
        "repayment_probability": 0.42,
        "threshold": 0.50,
        "top_reasons": [
            {"feature": "checking_status", "value": "<0", "direction": "lowers"},
            {"feature": "duration", "value": 48, "direction": "lowers"},
            {"feature": "credit_history", "value": "existing paid", "direction": "helps"},
        ],
        "suggestions": [
            {
                "feature": "duration",
                "from": "48 months",
                "to": "24 months",
                "new_probability": 0.54,
            },
            {
                "feature": "credit_amount",
                "from": "12000",
                "to": "7200",
                "new_probability": 0.52,
            },
        ],
    }

    print("--- ENGLISH ---")
    print(json.dumps(explain_decision(sample_record, lang="en"), indent=2, ensure_ascii=False))
    print("\n--- HINDI ---")
    print(json.dumps(explain_decision(sample_record, lang="hi"), indent=2, ensure_ascii=False))
    print("\n--- AUDIT Q&A ---")
    print(answer_audit_question("What is the approval rate?", [sample_record]))
import json
import re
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

CF_HI_KEYS = ("feature", "from", "to", "new_probability")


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
        "अनुमानित लोन चुकाने की संभावना बढ़ती है"
        if direction == "helps"
        else "अनुमानित लोन चुकाने की संभावना घटती है"
    )
    if val != "":
        return f"{label_hi} ({val}) के कारण {effect_hi}।"
    return f"{label_hi} के कारण {effect_hi}।"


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
    if not all(k in cf for k in CF_HI_KEYS):
        if cf.get("summary"):
            return f"{cf['summary']} (विवरण अंग्रेज़ी में)"
        return ""
    feat = cf.get("feature", "")
    label_hi = FEATURE_LABELS_HI.get(feat, feat.replace("_", " "))
    old_v = cf.get("from", "")
    new_v = cf.get("to", "")
    new_p = float(cf.get("new_probability", 0.0))
    return (
        f"यदि {label_hi} को '{old_v}' से बदलकर '{new_v}' किया जाए, "
        f"तो लोन चुकाने की अनुमानित संभावना {new_p:.1%} हो सकती है।"
    )


def from_audit_record(record: dict) -> dict:
    factors = list(record.get("lowering_factors", [])) + list(record.get("helping_factors", []))
    factors = sorted(factors, key=lambda f: abs(float(f.get("impact", 0.0))), reverse=True)[:5]
    details = [c for c in record.get("counterfactual_details", []) if isinstance(c, dict)]
    if not details:
        details = [{"summary": s} for s in record.get("counterfactuals", [])]
    return {
        "approved": record.get("decision") == "APPROVED",
        "repayment_probability": record.get("repayment_probability", 0.0),
        "threshold": record.get("threshold", 0.50),
        "top_reasons": factors,
        "suggestions": details,
        "review_flag": record.get("review_flag"),
    }


def explain_decision(decision_record: dict, lang: str = "en") -> dict:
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
        cf_lines = [] if approved else [x for x in (_format_cf_hi(c) for c in suggestions) if x]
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
    cf_lines = [] if approved else [x for x in (_format_cf_en(c) for c in suggestions) if x]
    note = "Grounded strictly in the scoring model's stored outputs and counterfactual checks."
    return {
        "language": "en",
        "headline": headline,
        "reasons": reason_lines,
        "counterfactuals": cf_lines,
        "grounding_note": note,
    }


def answer_audit_question(question: str, audit_records: list[dict]) -> str:
    if not audit_records:
        return "No saved audit records found yet. Score an application first to generate audit logs."

    words = set(re.findall(r"[a-z]+", question.lower()))
    total = len(audit_records)
    approved_count = sum(1 for r in audit_records if bool(r.get("approved")))
    rejected_count = total - approved_count

    if words & {"review", "borderline", "flag", "flagged"}:
        flagged = sum(1 for r in audit_records if r.get("review_flag"))
        return f"{flagged} of {total} logged decisions were flagged for human review (borderline score)."

    if words & {"rate", "percentage", "percent"}:
        rate = (approved_count / total) * 100.0
        return f"Approval rate across {total} logged decisions: {rate:.1f}% ({approved_count}/{total})."

    if words & {"many", "total", "count", "number"}:
        return f"Audit log summary: {total} total decisions ({approved_count} approved, {rejected_count} not approved)."

    if words & {"latest", "last", "recent", "why", "reason", "reasons", "explain"}:
        latest = audit_records[-1]
        prob = float(latest.get("repayment_probability", 0.0))
        status = "Approved" if latest.get("approved") else "Not Approved"
        reasons = latest.get("top_reasons", [])
        reason_text = ""
        if reasons:
            top_two = [_format_reason_en(r) for r in reasons[:2]]
            reason_text = " Top factors: " + " ".join(top_two)
        return f"Latest logged decision: {status} ({prob:.1%} repayment probability).{reason_text}"

    return (
        "I can answer only from saved records. Try: 'How many decisions?', 'What is the approval rate?', "
        "'How many were flagged for review?' or 'Why was the latest decision made?'"
    )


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

from datetime import datetime, timezone
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from explain import explain_applicant
from counterfactual import find_counterfactuals
from audit import append_audit_record, load_audit_records, records_to_summary_df
from grounded_explainer import explain_decision, answer_audit_question, from_audit_record

BASE_DIR = Path(__file__).parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
HOLDOUT_PATH = ARTIFACTS_DIR / "holdout.joblib"
RESULTS_DIR = BASE_DIR / "results Fairlend"
REVIEW_MARGIN = 0.05
MIN_GROUP_SIZE = 30

st.set_page_config(
    page_title="FairLend | Credit Decision Desk",
    page_icon="\u2696\ufe0f",
    layout="wide",
    initial_sidebar_state="expanded",
)

STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@500;600;700&family=Inter:wght@400;500;600&family=IBM+Plex+Mono:wght@500;600&family=Noto+Sans+Devanagari:wght@400;600&display=swap');

:root {
  --ivory: #F6F2EA;
  --paper: #FFFDF8;
  --ink: #0E1626;
  --text: #14181F;
  --muted: #5B6472;
  --rule: #D9D2C3;
  --brass: #B08D57;
  --brass-deep: #9A7B4F;
  --green: #2F6B4F;
  --oxblood: #8C2F39;
  --navy: #0B1220;
}

html, body, .stApp, [data-testid="stAppViewContainer"] {
  background-color: var(--ivory) !important;
  font-family: 'Inter', 'Noto Sans Devanagari', 'Nirmala UI', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
  color: var(--text) !important;
}
[data-testid="stHeader"] { background: transparent !important; }
footer, #MainMenu { visibility: hidden; }
.block-container { padding-top: 2.2rem !important; max-width: 1180px !important; }

h1, h2, h3, h4, h5 {
  font-family: 'Playfair Display', Georgia, 'Times New Roman', serif !important;
  color: var(--ink) !important;
  font-weight: 600 !important;
  letter-spacing: -0.01em !important;
}
.main p, .main li, .main label,
[data-testid="stMain"] p, [data-testid="stMain"] li, [data-testid="stMain"] label {
  color: var(--text) !important;
}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * {
  color: var(--muted) !important;
}
hr { border-color: var(--rule) !important; }

/* Sidebar */
[data-testid="stSidebar"] {
  background-color: var(--navy) !important;
  border-right: 1px solid #1B2740 !important;
}
[data-testid="stSidebar"] * { color: #E8E2D4 !important; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * { color: #9AA4B5 !important; }
[data-testid="stSidebar"] code {
  background: #16233B !important;
  color: #D8BE8A !important;
  border-radius: 4px;
  padding: 1px 6px;
}
[data-testid="stSidebar"] hr { border-color: #1B2740 !important; }
[data-testid="stSidebar"] div[role="radiogroup"] label {
  padding: 8px 12px;
  border-radius: 8px;
  margin-bottom: 2px;
}
[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
  background: rgba(176, 141, 87, 0.16);
}
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
  background: rgba(176, 141, 87, 0.26);
}
.brand-mark {
  font-family: 'Playfair Display', Georgia, serif;
  font-size: 1.45rem;
  font-weight: 700;
  letter-spacing: 0.22em;
  color: #F6F2EA;
}
.brand-sub {
  font-size: 0.7rem;
  letter-spacing: 0.18em;
  text-transform: uppercase;
  color: #B08D57 !important;
  margin-top: 2px;
}

/* Hero */
.hero-box {
  background: linear-gradient(120deg, #0B1220 0%, #14213A 100%);
  padding: 28px 34px;
  border-radius: 14px;
  margin-bottom: 1.4rem;
  border: 1px solid #1B2740;
  box-shadow: 0 12px 28px -12px rgba(11, 18, 32, 0.45);
}
.hero-eyebrow {
  font-size: 0.7rem;
  letter-spacing: 0.22em;
  text-transform: uppercase;
  color: #D8BE8A;
  margin-bottom: 8px;
}
.hero-title {
  font-family: 'Playfair Display', Georgia, serif;
  font-size: 2rem;
  font-weight: 600;
  color: #F6F2EA;
  margin-bottom: 6px;
}
.hero-sub { font-size: 0.95rem; color: #C9C2B2; margin: 0; }

/* Banner */
.proto-banner {
  background: #F1E4C3;
  color: #5A4513;
  border: 1px solid #D9C28E;
  border-radius: 10px;
  padding: 10px 16px;
  font-size: 0.85rem;
  margin-bottom: 1.2rem;
}

/* Metrics */
[data-testid="stMetric"] {
  background-color: var(--paper) !important;
  border: 1px solid var(--rule) !important;
  border-radius: 12px !important;
  padding: 16px 20px !important;
  box-shadow: 0 2px 8px rgba(14, 22, 38, 0.05) !important;
}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {
  color: var(--muted) !important;
  font-size: 0.74rem !important;
  font-weight: 600 !important;
  letter-spacing: 0.08em !important;
  text-transform: uppercase !important;
}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {
  color: var(--ink) !important;
  font-family: 'IBM Plex Mono', ui-monospace, Consolas, monospace !important;
  font-weight: 600 !important;
}

/* Buttons */
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
  background: var(--ink) !important;
  border: 1px solid var(--ink) !important;
  border-radius: 8px !important;
  padding: 0.55rem 1.2rem !important;
  box-shadow: none !important;
  transition: all 0.15s ease !important;
}
.stButton > button p, .stDownloadButton > button p, [data-testid="stFormSubmitButton"] > button p,
.stButton > button span, .stDownloadButton > button span, [data-testid="stFormSubmitButton"] > button span {
  color: #F6F2EA !important;
  font-weight: 600 !important;
}
.stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {
  background: var(--brass-deep) !important;
  border-color: var(--brass-deep) !important;
}

/* Form and inputs */
[data-testid="stForm"] {
  background: var(--paper) !important;
  border: 1px solid var(--rule) !important;
  border-radius: 14px !important;
  padding: 22px 24px !important;
}
[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div {
  background-color: #FBF8F1 !important;
  border-color: var(--rule) !important;
}
[data-baseweb="input"] input, [data-baseweb="select"] * { color: var(--text) !important; }
[data-testid="stExpander"] {
  background: var(--paper) !important;
  border: 1px solid var(--rule) !important;
  border-radius: 10px !important;
}

/* Decision elements */
.badge-approved, .badge-rejected {
  display: inline-block;
  padding: 4px 16px;
  border-radius: 4px;
  font-family: 'Inter', sans-serif;
  font-size: 0.8rem;
  font-weight: 700;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  vertical-align: middle;
  background: transparent;
}
.badge-approved { color: var(--green); border: 2px solid var(--green); }
.badge-rejected { color: var(--oxblood); border: 2px solid var(--oxblood); }

.factor-card-pos, .factor-card-neg {
  border-radius: 10px;
  padding: 12px 16px;
  margin-bottom: 10px;
  color: var(--text);
}
.factor-card-pos { background: #F0F6F2; border: 1px solid #C9DCCF; }
.factor-card-neg { background: #F9EFEF; border: 1px solid #E6C9CC; }
.factor-card-pos small { color: var(--green); font-family: 'IBM Plex Mono', monospace; }
.factor-card-neg small { color: var(--oxblood); font-family: 'IBM Plex Mono', monospace; }

.recourse-card {
  background: #FBF6E8;
  border: 1px solid #E2D3A8;
  border-radius: 10px;
  padding: 14px 18px;
  margin-bottom: 10px;
  color: var(--text);
}
.recourse-tag {
  display: inline-block;
  font-size: 0.68rem;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--brass-deep);
  font-weight: 700;
  margin-right: 10px;
}

.gauge { margin: 6px 0 4px 0; }
.gauge-track {
  position: relative;
  height: 12px;
  background: #E6DFCF;
  border-radius: 6px;
}
.gauge-fill { height: 100%; border-radius: 6px; }
.gauge-cut {
  position: absolute;
  top: -5px;
  width: 2px;
  height: 22px;
  background: var(--ink);
}
.gauge-legend {
  display: flex;
  justify-content: space-between;
  font-size: 0.75rem;
  color: var(--muted);
  margin-top: 8px;
}
</style>
"""
st.markdown(STYLE, unsafe_allow_html=True)


@st.cache_resource
def get_model_bundle() -> dict:
    return joblib.load(MODEL_PATH)


@st.cache_resource
def get_holdout_bundle() -> dict:
    return joblib.load(HOLDOUT_PATH)


def load_cv_summary() -> pd.DataFrame | None:
    if not RESULTS_DIR.exists():
        return None
    for f in RESULTS_DIR.glob("*.csv"):
        if "summary" in f.name.lower():
            try:
                return pd.read_csv(f)
            except Exception:
                pass
    return None


def render_hero(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="hero-box"><div class="hero-eyebrow">{eyebrow}</div>'
        f'<div class="hero-title">{title}</div><p class="hero-sub">{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def render_gauge(proba: float, threshold: float, approved: bool) -> None:
    fill = "#2F6B4F" if approved else "#8C2F39"
    p = min(max(float(proba), 0.0), 1.0) * 100
    t = min(max(float(threshold), 0.0), 1.0) * 100
    st.markdown(
        f'<div class="gauge"><div class="gauge-track">'
        f'<div class="gauge-fill" style="width:{p:.1f}%;background:{fill}"></div>'
        f'<div class="gauge-cut" style="left:{t:.1f}%"></div></div>'
        f'<div class="gauge-legend"><span>0%</span>'
        f'<span>Score {p:.1f}% | Cutoff {t:.0f}% (black tick)</span><span>100%</span></div></div>',
        unsafe_allow_html=True,
    )


def render_group_fairness(group_series: pd.Series, y_pred: np.ndarray, y_true: pd.Series, label: str) -> None:
    st.markdown(f"#### {label}")
    g_clean = group_series.astype(str).fillna("Unknown")
    frame = pd.DataFrame({
        "group": g_clean,
        "approved": y_pred,
        "correct": (y_pred == np.asarray(y_true)).astype(int),
    })
    summary = (
        frame.groupby("group", observed=False)
        .agg(
            count=("approved", "count"),
            approval_rate=("approved", "mean"),
            accuracy=("correct", "mean"),
        )
        .reset_index()
    )
    summary["approval_rate_pct"] = (summary["approval_rate"] * 100).round(1)
    summary["accuracy_pct"] = (summary["accuracy"] * 100).round(1)

    rates = summary["approval_rate"].to_numpy()
    if len(rates) >= 2:
        max_rate = float(np.max(rates))
        min_rate = float(np.min(rates))
        gap_pct = (max_rate - min_rate) * 100
        ratio = (min_rate / max_rate) if max_rate > 0 else 0.0
        c_a, c_b = st.columns(2)
        c_a.metric("Parity Gap (Max - Min)", f"{gap_pct:.1f} pp")
        c_b.metric("Disparate Impact Ratio", f"{ratio:.2f}")

    st.bar_chart(summary.set_index("group")["approval_rate_pct"], color="#1F2A44")
    st.dataframe(
        summary[["group", "count", "approval_rate_pct", "accuracy_pct"]].rename(columns={
            "group": label,
            "count": "Applicants",
            "approval_rate_pct": "Approval Rate (%)",
            "accuracy_pct": "Accuracy (%)",
        }),
        width="stretch",
        hide_index=True,
    )
    small = summary[summary["count"] < MIN_GROUP_SIZE]
    if not small.empty:
        names = ", ".join(small["group"].astype(str))
        st.caption(f"Fewer than {MIN_GROUP_SIZE} applicants in: {names}. Rates for these groups are unreliable.")


bundle = get_model_bundle()
holdout = get_holdout_bundle()
defaults = bundle["defaults"]
options = bundle["options"]
model_version = bundle["model_version"]

with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="brand-mark">FAIRLEND</div>'
        '<div class="brand-sub">Credit Decision Desk</div></div>',
        unsafe_allow_html=True,
    )
    st.caption("Explainable & Auditable Credit Scoring")
    st.divider()
    page = st.radio(
        "Workspace",
        ["Apply", "Decision", "Lender View", "Audit Log", "About"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption(f"Model: `{model_version}`")
    st.caption("Dataset: German Credit (`credit-g`)")

st.markdown(
    '<div class="proto-banner">Prototype on public proxy data (German Credit). '
    "Sensitive attributes are excluded from model training. Not for real lending decisions.</div>",
    unsafe_allow_html=True,
)

if "latest_decision" not in st.session_state:
    st.session_state["latest_decision"] = None

if "preset_values" not in st.session_state:
    st.session_state["preset_values"] = {
        "credit_amount": float(defaults.get("credit_amount", 2500.0)),
        "duration": int(defaults.get("duration", 24)),
        "installment_commitment": int(defaults.get("installment_commitment", 2)),
        "checking_status": defaults.get("checking_status", "no checking"),
        "savings_status": defaults.get("savings_status", "<100"),
        "employment": defaults.get("employment", "1<=X<4"),
        "threshold": 0.50,
    }

if page == "Apply":
    render_hero(
        "Application Desk",
        "Loan Application",
        "Complete the borrower profile below or load a sample scenario to inspect live scoring and recourse.",
    )

    st.markdown("**Quick Demo Scenarios** (1-click fill):")
    p1, p2, p3 = st.columns(3)
    if p1.button("Strong Profile (Likely Approved)", width="stretch"):
        st.session_state["preset_values"] = {
            "credit_amount": 2200.0,
            "duration": 12,
            "installment_commitment": 2,
            "checking_status": ">=200" if ">=200" in options.get("checking_status", []) else defaults.get("checking_status"),
            "savings_status": ">=1000" if ">=1000" in options.get("savings_status", []) else defaults.get("savings_status"),
            "employment": "4<=X<7" if "4<=X<7" in options.get("employment", []) else defaults.get("employment"),
            "threshold": 0.50,
        }
        st.rerun()

    if p2.button("Borderline Applicant (Recourse Demo)", width="stretch"):
        st.session_state["preset_values"] = {
            "credit_amount": 8500.0,
            "duration": 36,
            "installment_commitment": 4,
            "checking_status": "<0" if "<0" in options.get("checking_status", []) else defaults.get("checking_status"),
            "savings_status": "<100" if "<100" in options.get("savings_status", []) else defaults.get("savings_status"),
            "employment": "1<=X<4" if "1<=X<4" in options.get("employment", []) else defaults.get("employment"),
            "threshold": 0.55,
        }
        st.rerun()

    if p3.button("High-Amount Long-Term Request", width="stretch"):
        st.session_state["preset_values"] = {
            "credit_amount": 14000.0,
            "duration": 48,
            "installment_commitment": 4,
            "checking_status": "0<=X<200" if "0<=X<200" in options.get("checking_status", []) else defaults.get("checking_status"),
            "savings_status": "<100" if "<100" in options.get("savings_status", []) else defaults.get("savings_status"),
            "employment": "<1" if "<1" in options.get("employment", []) else defaults.get("employment"),
            "threshold": 0.50,
        }
        st.rerun()

    pv = st.session_state["preset_values"]

    with st.form("apply_form"):
        st.subheader("1. Loan Terms")
        c1, c2, c3 = st.columns(3)
        with c1:
            credit_amount = st.number_input(
                "Loan Amount",
                min_value=250.0,
                max_value=25000.0,
                value=float(pv["credit_amount"]),
                step=100.0,
            )
        with c2:
            duration = st.number_input(
                "Duration (Months)",
                min_value=4,
                max_value=72,
                value=int(pv["duration"]),
                step=1,
            )
        with c3:
            installment_commitment = st.number_input(
                "Installment Burden (1-6 scale)",
                min_value=1,
                max_value=6,
                value=int(pv["installment_commitment"]),
                step=1,
            )

        st.subheader("2. Financial Standing")
        f1, f2, f3 = st.columns(3)
        checking_opts = options.get("checking_status", ["no checking", "<0", "0<=X<200", ">=200"])
        savings_opts = options.get(
            "savings_status",
            ["no known savings", "<100", "100<=X<500", "500<=X<1000", ">=1000"],
        )
        emp_opts = options.get("employment", [])

        with f1:
            checking_status = st.selectbox(
                "Checking Account Balance",
                options=checking_opts,
                index=checking_opts.index(pv["checking_status"]) if pv["checking_status"] in checking_opts else 0,
            )
        with f2:
            savings_status = st.selectbox(
                "Savings Account Balance",
                options=savings_opts,
                index=savings_opts.index(pv["savings_status"]) if pv["savings_status"] in savings_opts else 0,
            )
        with f3:
            if emp_opts:
                employment = st.selectbox(
                    "Employment Tenure",
                    options=emp_opts,
                    index=emp_opts.index(pv["employment"]) if pv["employment"] in emp_opts else 0,
                )
            else:
                employment = defaults.get("employment", "")

        st.subheader("3. Policy Cutoff")
        threshold = st.slider(
            "Minimum Repayment Probability Required for Approval",
            min_value=0.10,
            max_value=0.90,
            value=float(pv["threshold"]),
            step=0.05,
        )

        st.caption(
            "Note: Fields not shown above use median/mode dataset defaults and are disclosed on the Decision screen."
        )
        submitted = st.form_submit_button("Evaluate Application")

    if submitted:
        applicant = dict(defaults)
        applicant.update({
            "credit_amount": float(credit_amount),
            "duration": int(duration),
            "installment_commitment": int(installment_commitment),
            "checking_status": checking_status,
            "savings_status": savings_status,
            "employment": employment,
        })

        explicit_fields = [
            "credit_amount",
            "duration",
            "installment_commitment",
            "checking_status",
            "savings_status",
            "employment",
        ]
        defaulted_fields = {
            k: defaults[k] for k in bundle["feature_cols"] if k not in explicit_fields
        }

        explanation = explain_applicant(applicant, bundle=bundle, top_k=5)
        cf = find_counterfactuals(applicant, threshold=threshold, bundle=bundle)
        proba = explanation["repayment_probability"]
        approved = bool(proba >= threshold)
        review_flag = (
            "Borderline score: route to human review"
            if abs(proba - threshold) <= REVIEW_MARGIN
            else None
        )

        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": model_version,
            "threshold": threshold,
            "repayment_probability": round(proba, 4),
            "decision": "APPROVED" if approved else "REJECTED",
            "review_flag": review_flag,
            "applicant_inputs": applicant,
            "defaulted_fields": defaulted_fields,
            "top_reasons": [r["sentence"] for r in explanation["top_reasons"]],
            "helping_factors": explanation["helping_factors"],
            "lowering_factors": explanation["lowering_factors"],
            "counterfactuals": [s["summary"] for s in cf["suggestions"]],
            "counterfactual_details": json.loads(json.dumps(cf["suggestions"], default=str)),
        }
        append_audit_record(record)
        st.session_state["latest_decision"] = record
        st.success("Application evaluated and logged! Open **Decision** in the left sidebar to inspect the full breakdown.")

elif page == "Decision":
    render_hero(
        "Decision Memo",
        "Applicant Decision & Explainability",
        "Plain-language SHAP factor attribution and actionable non-demographic recourse.",
    )
    latest = st.session_state.get("latest_decision")
    if not latest:
        st.info("No application evaluated yet in this session. Go to **Apply** to submit or load a sample profile.")
    else:
        proba = latest["repayment_probability"]
        thresh = latest["threshold"]
        approved = latest["decision"] == "APPROVED"

        badge_html = (
            '<span class="badge-approved">Approved</span>'
            if approved
            else '<span class="badge-rejected">Rejected</span>'
        )
        st.markdown(f"### Outcome: {badge_html}", unsafe_allow_html=True)
        st.caption(f"Model {latest['model_version']} | Evaluated {str(latest['timestamp'])[:19]} UTC")

        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted Repayment Probability", f"{proba:.1%}")
        c2.metric("Lender Approval Threshold", f"{thresh:.0%}")
        delta_pp = (proba - thresh) * 100
        c3.metric("Margin vs. Cutoff", f"{delta_pp:+.1f} pp")

        render_gauge(proba, thresh, approved)

        if latest.get("review_flag"):
            st.warning(latest["review_flag"])

        st.divider()
        st.subheader("Plain-Language Summary")
        lang_label = st.radio(
            "Explanation language",
            ["English", "\u0939\u093f\u0928\u094d\u0926\u0940"],
            horizontal=True,
            key="expl_lang",
        )
        lang = "en" if lang_label == "English" else "hi"
        expl = explain_decision(from_audit_record(latest), lang=lang)
        st.markdown(f"**{expl['headline']}**")
        for line in expl["reasons"]:
            st.markdown(f"- {line}")
        st.caption(expl["grounding_note"])

        st.divider()
        st.subheader("Key Drivers Behind This Score")
        col_help, col_hurt = st.columns(2)

        with col_help:
            st.markdown("##### Factors Helping Repayment Score")
            helping = latest.get("helping_factors", [])
            if helping:
                for item in helping:
                    st.markdown(
                        f'<div class="factor-card-pos"><strong>{item["label"].capitalize()}</strong>: '
                        f'{item["value"]}<br><small>Impact: {item["impact"]:+.3f} log-odds</small></div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("No strong positive drivers among top features.")

        with col_hurt:
            st.markdown("##### Factors Lowering Repayment Score")
            lowering = latest.get("lowering_factors", [])
            if lowering:
                for item in lowering:
                    st.markdown(
                        f'<div class="factor-card-neg"><strong>{item["label"].capitalize()}</strong>: '
                        f'{item["value"]}<br><small>Impact: {item["impact"]:+.3f} log-odds</small></div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("No strong negative drivers among top features.")

        st.divider()
        st.subheader("What Would Change This Decision")
        if approved:
            st.success("This application already meets or exceeds the approval cutoff.")
        elif lang == "hi" and expl["counterfactuals"]:
            for i, s in enumerate(expl["counterfactuals"], start=1):
                st.markdown(
                    f'<div class="recourse-card"><span class="recourse-tag">{i}</span>{s}</div>',
                    unsafe_allow_html=True,
                )
        elif latest["counterfactuals"]:
            for i, s in enumerate(latest["counterfactuals"], start=1):
                st.markdown(
                    f'<div class="recourse-card"><span class="recourse-tag">Option {i}</span>{s}</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.info(
                "No single-step adjustment on changeable loan/account fields crossed the threshold "
                "within the search range. Try lowering the loan amount further or shortening duration."
            )

        with st.expander("Transparency: Typical dataset defaults used for unasked fields"):
            st.json(latest["defaulted_fields"])

elif page == "Lender View":
    render_hero(
        "Lender Risk Desk",
        "Lender Fairness & Threshold Simulator",
        "Stress-test approval cutoffs on the 300-applicant holdout set and monitor demographic parity.",
    )

    thresh = st.slider("Lender Approval Threshold", 0.10, 0.90, 0.50, 0.05)
    y_true = holdout["y_test"]
    y_proba = np.asarray(holdout["y_proba"])
    y_pred = (y_proba >= thresh).astype(int)
    sens_df = holdout.get("sensitive_test")

    overall_acc = float((y_pred == np.asarray(y_true)).mean())
    overall_app = float(y_pred.mean())

    m1, m2, m3 = st.columns(3)
    m1.metric("Holdout Accuracy", f"{overall_acc:.1%}")
    m2.metric("Overall Approval Rate", f"{overall_app:.1%}")
    m3.metric("Holdout Sample Size", f"{len(y_pred)} applicants")

    st.divider()
    st.subheader("Group Approval Breakdown (Sensitive Features Excluded from Model)")

    if sens_df is not None and len(sens_df) == len(y_pred):
        g_col1, g_col2 = st.columns(2)
        if "personal_status" in sens_df.columns:
            with g_col1:
                render_group_fairness(sens_df["personal_status"], y_pred, y_true, "Personal Status")
                st.caption("The dataset has one combined status field, not a separate sex column.")
        if "age" in sens_df.columns:
            ages = pd.to_numeric(sens_df["age"], errors="coerce")
            age_buckets = pd.cut(
                ages,
                bins=[0, 24, 120],
                labels=["Under 25", "25 and over"],
                include_lowest=True,
            ).astype(str)
            with g_col2:
                render_group_fairness(age_buckets, y_pred, y_true, "Age Group")
    else:
        st.info("No sensitive attribute columns found in holdout bundle.")

    st.divider()
    st.subheader("Multi-Split Cross-Validation Benchmark")
    cv_df = load_cv_summary()
    if cv_df is not None and not cv_df.empty:
        st.dataframe(cv_df.round(3), width="stretch", hide_index=True)
        fig_path = RESULTS_DIR / "fig4_fairness_ranges.png"
        if fig_path.exists():
            st.image(str(fig_path), width="stretch")
        st.caption(
            "Means and 2.5th to 97.5th percentile ranges over 50 train-test splits of 1,000 records. "
            "The live metrics above use a single 70/30 holdout split."
        )
    else:
        st.caption("Cross-validation summary not found in this deployment.")

elif page == "Audit Log":
    render_hero(
        "Audit Ledger",
        "Decision Audit Log",
        "Append-only, version-stamped record of every scored application for compliance and review.",
    )
    records = load_audit_records()
    if not records:
        st.info("No decisions logged yet. Evaluate an application on the **Apply** page to create an entry.")
    else:
        approved_count = sum(1 for r in records if r.get("decision") == "APPROVED")
        a1, a2, a3 = st.columns(3)
        a1.metric("Total Decisions Logged", len(records))
        a2.metric("Approved Count", approved_count)
        a3.metric("Logged Approval Rate", f"{(approved_count / len(records)):.1%}")

        summary_df = records_to_summary_df(records)
        st.dataframe(summary_df, width="stretch", hide_index=True)

        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                "Download Summary (CSV)",
                data=summary_df.to_csv(index=False),
                file_name="fairlend_audit_summary.csv",
                mime="text/csv",
                width="stretch",
            )
        with dl2:
            st.download_button(
                "Download Full Records (JSONL)",
                data="\n".join(json.dumps(r) for r in records),
                file_name="fairlend_audit_log.jsonl",
                mime="application/jsonl",
                width="stretch",
            )

        with st.expander("Inspect Latest Raw Audit Record (JSON)"):
            st.json(records[-1])

        st.divider()
        st.subheader("Ask the Audit Log")
        question = st.text_input(
            "Ask a question about the logged decisions",
            placeholder="e.g. What is the approval rate?",
        )
        if question.strip():
            st.info(answer_audit_question(question, [from_audit_record(r) for r in records]))
        st.caption(
            "Answers come only from saved records. Supported: number of decisions, approval rate, "
            "how many were flagged for review, and the latest decision with its reasons."
        )

elif page == "About":
    render_hero(
        "Governance",
        "About FairLend & Model Governance",
        "Scope, architecture, and ethical boundaries of this prototype.",
    )
    st.subheader("Decision & Governance Pipeline")
    st.graphviz_chart(
        """
        digraph FairLend {
            rankdir=LR;
            bgcolor="transparent";
            node [shape=box, style="rounded,filled", fillcolor="#FFFDF8", color="#D9D2C3", fontname="Sans-Serif", fontcolor="#14181F"];
            Apply [label="1. Apply\nLoan & Financial Inputs"];
            Model [label="2. Scoring Pipeline\nLogistic Regression", fillcolor="#EFE9DC"];
            Explain [label="3. SHAP & Recourse\nPlain Reasons + Counterfactuals"];
            Audit [label="4. Decision & Audit\nOutcome + JSONL/CSV Log", fillcolor="#E4F0E8", color="#9CC5AB"];
            Fairness [label="5. Lender View\nThreshold & Group Parity", fillcolor="#F1E4C3", color="#D9C28E"];

            Apply -> Model -> Explain -> Audit;
            Model -> Fairness;
        }
        """
    )
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            "### What Is Built\n"
            f"- **Interpretable Scoring (`{model_version}`):** Logistic Regression trained on non-sensitive financial and loan attributes.\n"
            "- **Plain-Language Attribution:** SHAP feature contributions mapped to human-readable sentences.\n"
            "- **Grounded Explanations (English and Hindi):** Template-based text generated only from stored decision records. No language model is involved.\n"
            "- **Ethical Counterfactual Recourse:** Searches only changeable financial/loan parameters, never demographic or proxy fields.\n"
            "- **Human Review Flag:** Scores within 5 points of the cutoff are marked for human review.\n"
            "- **Fairness & Auditability:** Live threshold parity auditing and downloadable JSONL/CSV decision trails."
        )
    with c2:
        st.markdown(
            "### Limitations & Guardrails\n"
            "- **Proxy Benchmark Data:** Built on the public German Credit (`credit-g`) dataset, which reflects historical lending records rather than contemporary borrowers.\n"
            "- **Protected Attributes:** `personal_status`, `age` and `foreign_worker` are withheld from model training.\n"
            "- **Reasons Reflect the Data:** Some reasons mirror quirks of this dataset and are not causal rules.\n"
            "- **Prototype Status:** Designed for demonstration and fairness evaluation, **not for real lending decisions**."
        )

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

ARTIFACTS_DIR = Path("artifacts")
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
HOLDOUT_PATH = ARTIFACTS_DIR / "holdout.joblib"
RESULTS_DIR = Path(__file__).parent / "results Fairlend"

st.set_page_config(
    page_title="FairLend | Transparent Credit Scoring",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
  @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

  /* Base Canvas & Typography */
  html, body, .stApp, [data-testid="stAppViewContainer"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
    background-color: #F4F7FA !important;
    color: #0F172A !important;
  }

  /* Sidebar Styling */
  [data-testid="stSidebar"] {
    background-color: #0B132B !important;
    border-right: 1px solid #1E293B !important;
  }
  [data-testid="stSidebar"] * {
    color: #F8FAFC !important;
  }
  [data-testid="stSidebar"] .stRadio label:hover {
    background-color: rgba(13, 148, 136, 0.18) !important;
    border-radius: 8px;
  }

  /* Hero Banner */
  .hero-box {
    background: linear-gradient(125deg, #0B132B 0%, #1C2541 60%, #0F766E 100%) !important;
    color: #FFFFFF !important;
    padding: 26px 30px !important;
    border-radius: 16px !important;
    box-shadow: 0 10px 25px -5px rgba(11, 19, 43, 0.18) !important;
    margin-bottom: 1.5rem !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
  }
  .hero-box .hero-title {
    font-size: 1.75rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em !important;
    color: #FFFFFF !important;
    margin-bottom: 6px !important;
  }
  .hero-box .hero-sub {
    font-size: 0.98rem !important;
    color: #CBD5E1 !important;
    margin: 0 !important;
  }

  /* Elevated Metric & Content Cards */
  [data-testid="stMetric"], .metric-card, .info-card, [class*="card"] {
    background-color: #FFFFFF !important;
    color: #0F172A !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 14px !important;
    padding: 16px 20px !important;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04) !important;
  }
  [data-testid="stMetricLabel"] * {
    color: #475569 !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
  }
  [data-testid="stMetricValue"] * {
    color: #0B132B !important;
    font-weight: 700 !important;
  }

  /* Primary Action Buttons */
  .stButton > button, .stDownloadButton > button {
    background: linear-gradient(135deg, #0D9488 0%, #0F766E 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.55rem 1.25rem !important;
    font-weight: 600 !important;
    box-shadow: 0 4px 10px rgba(13, 148, 136, 0.25) !important;
    transition: all 0.2s ease !important;
  }
  .stButton > button:hover, .stDownloadButton > button:hover {
    background: linear-gradient(135deg, #0F766E 0%, #115E59 100%) !important;
    transform: translateY(-1px);
  }

  /* Tables & Dataframes */
  [data-testid="stDataFrame"] {
    background-color: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 12px !important;
    overflow: hidden !important;
  }

  /* Form Inputs & Labels */
  .stApp label, .stApp p, .stApp li {
    color: #1E293B !important;
  }
  h1, h2, h3, h4 {
    color: #0B132B !important;
    letter-spacing: -0.015em !important;
  }
</style>
    """,
    unsafe_allow_html=True,
)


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


def render_hero(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero-box">
            <div class="hero-title">{title}</div>
            <p class="hero-sub">{subtitle}</p>
        </div>
        """,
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

    st.bar_chart(summary.set_index("group")["approval_rate_pct"], color="#0F172A")
    st.dataframe(
        summary[["group", "count", "approval_rate_pct", "accuracy_pct"]].rename(columns={
            "group": label,
            "count": "Applicants",
            "approval_rate_pct": "Approval Rate (%)",
            "accuracy_pct": "Accuracy (%)",
        }),
        use_container_width=True,
        hide_index=True,
    )


bundle = get_model_bundle()
holdout = get_holdout_bundle()
defaults = bundle["defaults"]
options = bundle["options"]
model_version = bundle["model_version"]

with st.sidebar:
    st.markdown("##  FairLend")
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
        "Loan Application",
        "Complete the borrower profile below or load a sample scenario to inspect live scoring and recourse.",
    )

    st.markdown("**Quick Demo Scenarios** (1-click fill):")
    p1, p2, p3 = st.columns(3)
    if p1.button("Strong Profile (Likely Approved)", use_container_width=True):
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

    if p2.button("Borderline Applicant (Recourse Demo)", use_container_width=True):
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

    if p3.button("High-Amount Long-Term Request", use_container_width=True):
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

        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": model_version,
            "threshold": threshold,
            "repayment_probability": round(proba, 4),
            "decision": "APPROVED" if approved else "REJECTED",
            "applicant_inputs": applicant,
            "defaulted_fields": defaulted_fields,
            "top_reasons": [r["sentence"] for r in explanation["top_reasons"]],
            "helping_factors": explanation["helping_factors"],
            "lowering_factors": explanation["lowering_factors"],
            "counterfactuals": [s["summary"] for s in cf["suggestions"]],
        }
        append_audit_record(record)
        st.session_state["latest_decision"] = record
        st.success("Application evaluated and logged! Open **Decision** in the left sidebar to inspect the full breakdown.")

elif page == "Decision":
    render_hero(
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
            '<span class="badge-approved">APPROVED</span>'
            if approved
            else '<span class="badge-rejected">REJECTED</span>'
        )
        st.markdown(f"### Outcome: {badge_html}", unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted Repayment Probability", f"{proba:.1%}")
        c2.metric("Lender Approval Threshold", f"{thresh:.0%}")
        delta_pp = (proba - thresh) * 100
        c3.metric("Margin vs. Cutoff", f"{delta_pp:+.1f} pp")

        st.progress(min(max(float(proba), 0.0), 1.0))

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
        elif latest["counterfactuals"]:
            for s in latest["counterfactuals"]:
                st.markdown(f'<div class="recourse-card"> {s}</div>', unsafe_allow_html=True)
        else:
            st.info(
                "No single-step adjustment on changeable loan/account fields crossed the threshold "
                "within the search range. Try lowering the loan amount further or shortening duration."
            )

        with st.expander("Transparency: Typical dataset defaults used for unasked fields"):
            st.json(latest["defaulted_fields"])

elif page == "Lender View":
    render_hero(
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
        if "age" in sens_df.columns:
            ages = pd.to_numeric(sens_df["age"], errors="coerce")
            age_buckets = pd.cut(
                ages,
                bins=[0, 29, 45, 120],
                labels=["Under 30", "30 to 45", "Over 45"],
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
        st.dataframe(cv_df, use_container_width=True, hide_index=True)
    else:
        st.caption(
            "Live slider metrics reflect a single 70/30 holdout split (300 applicants). "
            "Multi-split cross-validation summaries live in your results directory."
        )

elif page == "Audit Log":
    render_hero(
        "Decision Audit Log",
        "Immutable, version-stamped record of every scored application for compliance and review.",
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
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                "Download Summary (CSV)",
                data=summary_df.to_csv(index=False),
                file_name="fairlend_audit_summary.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with dl2:
            st.download_button(
                "Download Full Records (JSONL)",
                data="\n".join(json.dumps(r) for r in records),
                file_name="fairlend_audit_log.jsonl",
                mime="application/jsonl",
                use_container_width=True,
            )

        with st.expander("Inspect Latest Raw Audit Record (JSON)"):
            st.json(records[-1])

elif page == "About":
    render_hero(
        "About FairLend & Model Governance",
        "Scope, architecture, and ethical boundaries of this prototype.",
    )
    st.subheader("Decision & Governance Pipeline")
    st.graphviz_chart(
        """
        digraph FairLend {
            rankdir=LR;
            node [shape=box, style="rounded,filled", fillcolor="#FFFFFF", color="#CBD5E1", fontname="Sans-Serif"];
            Apply [label="1. Apply\nLoan & Financial Inputs"];
            Model [label="2. Scoring Pipeline\nLogistic Regression", fillcolor="#F1F5F9"];
            Explain [label="3. SHAP & Recourse\nPlain Reasons + Counterfactuals"];
            Audit [label="4. Decision & Audit\nOutcome + JSONL/CSV Log", fillcolor="#ECFDF5", color="#6EE7B7"];
            Fairness [label="5. Lender View\nThreshold & Group Parity", fillcolor="#EFF6FF", color="#93C5FD"];

            Apply -> Model -> Explain -> Audit;
            Model -> Fairness;
        }
        """
    )
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            "### What Is Built\n"
            f"- **Interpretable Scoring (`{model_version}`):** Calibrated Logistic Regression trained on non-sensitive financial and loan attributes.\n"
            "- **Plain-Language Attribution:** SHAP feature contributions mapped to human-readable sentences.\n"
            "- **Ethical Counterfactual Recourse:** Searches only changeable financial/loan parametersâ€”never demographic or proxy fields.\n"
            "- **Fairness & Auditability:** Live threshold parity auditing and downloadable JSONL/CSV decision trails."
        )
    with c2:
        st.markdown(
            "### Limitations & Guardrails\n"
            "- **Proxy Benchmark Data:** Built on the public German Credit (`credit-g`) dataset, which reflects historical lending records rather than contemporary borrowers.\n"
            "- **Protected Attributes:** `personal_status`, `age` and `foreign_worker` are withheld from model training.\n"
            "- **Prototype Status:** Designed for demonstration and fairness evaluationâ€”**not for real lending decisions**."
        )




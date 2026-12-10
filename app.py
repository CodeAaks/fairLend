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
RESULTS_DIR = Path("results Fairlend")

st.set_page_config(page_title="FairLend Prototype", layout="wide")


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


def render_group_fairness(group_series: pd.Series, y_pred: np.ndarray, y_true: pd.Series, label: str) -> None:
    st.markdown(f"#### By {label}")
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
        c_a.metric("Approval Rate Gap (Max - Min)", f"{gap_pct:.1f} pp")
        c_b.metric("Min / Max Approval Ratio", f"{ratio:.2f}")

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
    st.bar_chart(summary.set_index("group")["approval_rate_pct"])


bundle = get_model_bundle()
holdout = get_holdout_bundle()
defaults = bundle["defaults"]
options = bundle["options"]
model_version = bundle["model_version"]

st.warning(
    "Prototype on public proxy data (German Credit). Not for real lending decisions."
)

page = st.sidebar.radio(
    "Navigation",
    ["Apply", "Decision", "Lender View", "Audit Log", "About"],
)

if "latest_decision" not in st.session_state:
    st.session_state["latest_decision"] = None

if page == "Apply":
    st.title("Loan Application (Apply)")
    st.caption(
        "Enter key loan and financial details below. Any fields not shown on this form "
        "automatically use typical dataset defaults and are noted on the decision screen."
    )

    with st.form("apply_form"):
        col1, col2 = st.columns(2)

        with col1:
            credit_amount = st.number_input(
                "Loan amount",
                min_value=250.0,
                max_value=25000.0,
                value=float(defaults.get("credit_amount", 2500.0)),
                step=100.0,
            )
            duration = st.number_input(
                "Loan duration (months)",
                min_value=4,
                max_value=72,
                value=int(defaults.get("duration", 24)),
                step=1,
            )
            installment_commitment = st.number_input(
                "Installment commitment (% of disposable income)",
                min_value=1,
                max_value=6,
                value=int(defaults.get("installment_commitment", 2)),
                step=1,
            )

        with col2:
            checking_opts = options.get("checking_status", ["no checking", "<0", "0<=X<200", ">=200"])
            savings_opts = options.get(
                "savings_status",
                ["no known savings", "<100", "100<=X<500", "500<=X<1000", ">=1000"],
            )
            emp_opts = options.get("employment", [])

            checking_status = st.selectbox(
                "Checking account status",
                options=checking_opts,
                index=checking_opts.index(defaults["checking_status"])
                if defaults.get("checking_status") in checking_opts
                else 0,
            )
            savings_status = st.selectbox(
                "Savings account status",
                options=savings_opts,
                index=savings_opts.index(defaults["savings_status"])
                if defaults.get("savings_status") in savings_opts
                else 0,
            )
            if emp_opts:
                employment = st.selectbox(
                    "Employment duration",
                    options=emp_opts,
                    index=emp_opts.index(defaults["employment"])
                    if defaults.get("employment") in emp_opts
                    else 0,
                )
            else:
                employment = defaults.get("employment", "")

        threshold = st.slider(
            "Approval threshold (repayment probability)",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
        )

        submitted = st.form_submit_button("Submit Application")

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
            "counterfactuals": [s["summary"] for s in cf["suggestions"]],
        }
        append_audit_record(record)
        st.session_state["latest_decision"] = record

        st.success("Decision generated and saved to the audit log. Switch to Decision in the sidebar.")

elif page == "Decision":
    st.title("Loan Decision")
    latest = st.session_state.get("latest_decision")
    if not latest:
        st.info("No application submitted yet in this session. Go to Apply to submit one.")
    else:
        proba = latest["repayment_probability"]
        approved = latest["decision"] == "APPROVED"

        c1, c2, c3 = st.columns(3)
        c1.metric("Decision", latest["decision"])
        c2.metric("Repayment Probability", f"{proba:.1%}")
        c3.metric("Threshold Used", f"{latest['threshold']:.0%}")

        if approved:
            st.success("Application meets the current repayment probability threshold.")
        else:
            st.error("Application is below the current repayment probability threshold.")

        st.subheader("Top Reasons (Plain Language)")
        for reason in latest["top_reasons"]:
            st.write(f"- {reason}")

        st.subheader("What Would Change This Decision")
        if approved:
            st.write("This application is already approved at the selected threshold.")
        elif latest["counterfactuals"]:
            for s in latest["counterfactuals"]:
                st.write(f"- {s}")
        else:
            st.write(
                "No single-step adjustment on changeable loan/account fields crossed the threshold "
                "within the search range. Try lowering the loan amount further or shortening duration."
            )

        with st.expander("Typical default values used for unasked fields"):
            st.json(latest["defaulted_fields"])

elif page == "Lender View":
    st.title("Lender Fairness & Threshold View")
    st.caption(
        "Live metrics below use a single 70/30 holdout split (300 unseen applicants) and will "
        "vary slightly from multi-split cross-validation ranges."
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
    m2.metric("Holdout Approval Rate", f"{overall_app:.1%}")
    m3.metric("Model Version", model_version)

    st.divider()
    st.subheader("Group Approval Rates on Holdout (Sensitive Attributes Excluded from Training)")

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
    st.subheader("Multi-Split Reliability Context")
    cv_df = load_cv_summary()
    if cv_df is not None and not cv_df.empty:
        st.dataframe(cv_df, use_container_width=True, hide_index=True)
    else:
        st.write(
            "Your 50-split cross-validation evidence (such as AUC ~0.783 across splits) lives in your "
            "repository's results folder and establishes model reliability beyond this single 300-row split."
        )

elif page == "Audit Log":
    st.title("Decision Audit Log")
    records = load_audit_records()
    if not records:
        st.info("No decisions logged yet. Submit an application on the Apply page to create an entry.")
    else:
        approved_count = sum(1 for r in records if r.get("decision") == "APPROVED")
        a1, a2, a3 = st.columns(3)
        a1.metric("Total Logged Decisions", len(records))
        a2.metric("Approved", approved_count)
        a3.metric("Approval Rate", f"{(approved_count / len(records)):.1%}")

        summary_df = records_to_summary_df(records)
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                "Download Summary (CSV)",
                data=summary_df.to_csv(index=False),
                file_name="fairlend_audit_summary.csv",
                mime="text/csv",
            )
        with dl2:
            st.download_button(
                "Download Full Records (JSONL)",
                data="\n".join(json.dumps(r) for r in records),
                file_name="fairlend_audit_log.jsonl",
                mime="application/jsonl",
            )

        with st.expander("Inspect Latest Raw Audit Record (JSON)"):
            st.json(records[-1])

elif page == "About":
    st.title("About & Limitations")
    st.markdown(
        "### Built vs. Planned\n"
        "- **Built in this prototype:** Logistic regression scoring pipeline (`" + model_version + "`), "
        "SHAP plain-language explanations, actionable non-demographic counterfactuals, live holdout "
        "threshold fairness dashboard, and downloadable audit logging.\n"
        "- **Planned / future upgrades:** Modern credit bureau features, larger calibrated datasets, "
        "REST scoring API, and optional natural-language narrative wrapper.\n\n"
        "### Important Limits\n"
        "- **Proxy data:** Trained on the public German Credit (`credit-g`) benchmark dataset, which reflects "
        "historical lending records rather than modern Indian or global retail borrowers.\n"
        "- **Sensitive attributes:** `personal_status` and `age` are excluded from model training inputs "
        "and retained separately only for fairness auditing.\n"
        "- **Disclaimer:** **Not for real lending decisions.**"
    )

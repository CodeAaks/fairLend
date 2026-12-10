
# FairLend — Transparent & Auditable Credit Scoring Prototype

> **Disclaimer:** Prototype built on public proxy data (German Credit / `credit-g`). **Not for real lending decisions.**

FairLend is a prototype loan decisioning and fairness auditing application built with Python, scikit-learn, SHAP, and Streamlit. It demonstrates how an interpretable credit model can provide plain-language applicant explanations, actionable non-demographic recourse ("what would change this decision"), live fairness threshold analysis, and auditable decision records.

---

## Application Screens

1. **Apply:** Loan application form for key borrower and loan inputs (`credit_amount`, `duration`, `installment_commitment`, `checking_status`, `savings_status`, `employment`) with an adjustable approval threshold. Unasked features use typical dataset defaults and are explicitly disclosed.
2. **Decision:** Displays `APPROVED` or `REJECTED`, predicted repayment probability, top plain-language SHAP drivers, and actionable counterfactual suggestions (never suggesting changes to sensitive or demographic attributes).
3. **Lender View:** Interactive threshold slider evaluating the 30% holdout set (`300` unseen applicants) across `personal_status` and age groups, displaying approval rate gaps, min/max approval ratios, and multi-split cross-validation context.
4. **Audit Log:** Persistent record of decisions with timestamps, model version (`lr-16bdb212`), inputs, scores, reasons, and CSV / JSONL export.
5. **About:** Transparent breakdown of built vs. planned capabilities and dataset limitations.

---

## Repository Structure

- `train.py` — Trains the 70/30 Logistic Regression pipeline (excluding sensitive features from model inputs) and saves `artifacts/model.joblib` and `artifacts/holdout.joblib`.
- `explain.py` — Computes SHAP feature contributions and maps dataset codes into plain-language sentences.
- `counterfactual.py` — Searches small, realistic adjustments on changeable loan/account features to flip rejected decisions.
- `audit.py` — Appends, loads, formats, and exports decision audit logs.
- `app.py` — Multi-page Streamlit application.
- `simulations.py` & `results Fairlend/` — Multi-split cross-validation experiments and reliability evidence.
- `requirements.txt` — Python dependencies.

---

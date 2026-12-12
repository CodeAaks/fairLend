# fairLend

An auditable, fairness-aware credit decisioning and evaluation prototype built on the German Credit dataset (`credit-g`). `fairLend` pairs a Logistic Regression scoring pipeline with multi-fold fairness analysis, actionable counterfactual recourse, proxy-attribute testing, English/Hindi grounded explanations, resilience benchmarks, and a FastAPI + SQLite scoring service.

> **Prototype Notice:** Built on public benchmark data (`credit-g`) for fairness auditing and decision-support evaluation—not for real lending decisions.

---

## Why Dropping Sensitive Features Isn't Enough

Removing protected attributes (`personal_status`, `age`, `foreign_worker`) from training is necessary, not sufficient:

- **Proxy Leakage:** Remaining financial features—such as loan duration, requested amount, savings, and checking status—still encode demographic signal (`0.697` ROC-AUC for `sex_is_female` and `0.779` ROC-AUC for `age_under_25`), allowing disparities to persist indirectly.
- **Threshold & Parity Trade-Offs:** Adjusting the approval cutoff shifts approval rates, accuracy, and group parity gaps across subgroups.
- **Actionable Recourse:** Denied applicants need realistic, non-demographic levers they can actually change rather than opaque scores.

`fairLend` addresses all three by pairing **live group-parity threshold simulation** with **mutable-only counterfactual recourse**, **proxy predictability diagnostics**, and an **immutable audit trail**.

---

## Core Capabilities

- **Fairness & Model Diagnostics:** Evaluates Logistic Regression alongside a Gradient Boosting benchmark across 50 cross-validation folds (10 repeats × 5 folds), tracking Independence, Separation, and Sufficiency across `sex` and `age` (`<25` vs. `25+`), threshold mitigation, and SHAP feature explanations.
- **Application-to-Audit Loop (`app.py`):** Supports end-to-end decisioning and audit tracking across application submission, decision breakdown, lender fairness inspection, and logged records.
- **Actionable Counterfactuals (`counterfactual.py`):** Generates recourse strictly over mutable financial attributes (`duration`, `credit_amount`, `installment_commitment`, `savings_status`, `checking_status`, `other_payment_plans`) without mutating demographic or immutable fields.
- **Proxy Attribute Testing (`proxy_check.py`):** Evaluates how strongly remaining features predict dropped sensitive attributes (`sex_is_female` and `age_under_25`) via 5-fold stratified cross-validation.
- **Grounded Multilingual Explanations (`grounded_explainer.py`):** Formats plain-language decision reasons and counterfactual options in English and Hindi—plus audit Q&A—strictly grounded in stored decision records.
- **Resilience & API Load Benchmarks (`resilience_test.py`, `api.py`, `load_test.py`):** Tests stability under missing data, input noise, and covariate shift, and benchmarks FastAPI + SQLite throughput and latency.

---

## Interface Preview

![Decision & Recourse](assets/decision-recourse.png)

![Lender View](assets/lender-parity.png)

---

## Benchmark Summary

### Proxy Predictability (`proxy_check.py`, 5-Fold Stratified CV)

| Target Attribute | ROC-AUC (Mean ± SD) | Accuracy | Majority Baseline | Lift |
| :--- | :---: | :---: | :---: | :---: |
| `sex_is_female` | `0.697 ± 0.022` | `70.9%` | `69.0%` | `+1.9%` |
| `age_under_25` | `0.779 ± 0.011` | `85.2%` | `85.1%` | `+0.1%` |

### Resilience Under Stress (`resilience_test.py`, 300-Sample Holdout)

| Scenario | Samples | ROC-AUC | Accuracy | Approval Rate | Mean Prob. |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Clean baseline | 300 | `0.772` | `0.740` | `0.760` | `0.698` |
| 20% missing cells (default fallback) | 300 | `0.734` | `0.740` | `0.833` | `0.728` |
| 25% numeric noise + 10% label flips | 300 | `0.747` | `0.720` | `0.793` | `0.709` |
| Covariate shift (+60% loan, +35% duration) | 300 | `0.775` | `0.727` | `0.667` | `0.632` |

### API Throughput & Latency (`api.py` + `load_test.py`, 2,000 Requests)

- **Throughput:** `64.6 requests/sec` (`30.941s` total)
- **Latency:** `13.54 ms` p50 | `15.46 ms` mean | `27.50 ms` p95 | `33.56 ms` p99

---

## Project Layout

```text
fairLend/
├── app.py                     # Interactive Streamlit decision & audit workflow
├── explain.py                 # Attribution and explanation helpers
├── counterfactual.py          # Mutable-only counterfactual recourse generator
├── proxy_check.py             # Proxy predictability check for sensitive attributes
├── grounded_explainer.py      # English & Hindi grounded explanations + audit Q&A
├── resilience_test.py         # Missing-data, noise, and covariate-shift tests
├── api.py                     # FastAPI scoring endpoint with SQLite logging
├── load_test.py               # Latency and throughput benchmark script
├── artifacts/                 # Model bundle (model.joblib) & holdout artifacts
└── results Fairlend/          # Saved benchmark outputs
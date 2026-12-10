# FairLend

Explainable, bias-audited credit scoring for thin-file borrowers. Prototype by Aakriti Karan for AI VIBEATHON 1.0.

## What it does
Predicts repayment with logistic regression (benchmark: gradient boosting), explains each decision with SHAP, and audits fairness across groups.

## What's in this repo
- `fairlend_claims_check.py`: repeated cross-validation, fairness checks and SHAP plots
- `results/`: figures and tables from the latest run

## How to run
Open a new Google Colab notebook, run `!pip install -q shap fairlearn`, then paste and run the script. It downloads the public German Credit dataset automatically.

## Results so far (German Credit, 50 train-test splits)
- AUC: logistic regression 0.783, gradient boosting 0.784. The difference's range includes zero, so the models are comparable.
- Fairness gaps are small for sex and larger for age (under 25 vs 25 and over). Sensitive attributes are not model inputs.
- Mitigation reduced the age independence gap (0.140 to 0.063) with no accuracy change, and did not help for sex.

## Limitations
- Public proxy dataset with 1,000 records, so results may not carry over to Indian lending data.
- Gaps show differences in outcomes, not proof of discrimination.
- The audit trail, model card, counterfactual explanations and the app are planned, not built.

## Credits
scikit-learn, SHAP, Fairlearn, the German Credit dataset (UCI/OpenML), *Fairness and Machine Learning* by Barocas, Hardt and Narayanan, and the RBI FREE-AI Committee report (2025).

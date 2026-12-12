# Model card — Credit risk predictive modelling

**Status:** Research prototype; frozen Phase 2 evaluation. Not approved for production.  
**Owner:** Suri Setty Vaishnavi (independent portfolio project).  
**Data:** LendingClub accepted loans, 2007–2018 Q4; modelling vintages 2011–2015.

## Purpose and intended use
Estimate eventual charge-off probability for historically accepted individual 36-month installment loans. Compare borrower/loan attributes (A) with underwriting-augmented inputs (B). Intended for retrospective research, model validation and illustrative economic scenarios. Not a 12-month PD, regulatory capital/CECL model, causal estimate, applicant approval engine or American Express model. No production lending or adverse-action use.

## Population and target
Fully Paid = 0; Charged Off = 1. Other outcomes excluded. Joint applications excluded. 603,350 records; train 2011–13: 157,993 (19,780 charge-offs); validation 2014: 162,570 (22,315); test 2015: 282,787 (42,089). Split by origination vintage, not by outcome availability. No verified charge-off event date; not a point-in-time backtest. Test feature coverage was inspected during population design; test performance was reserved until model freezing.

## Inputs and preprocessing
A: loan_amount, annual_income, individual_dti, fico_score, credit_history_months, open_accounts, total_accounts, delinquencies_2yrs, inquiries_6m, public_records, revolving_balance, revolving_utilization, loan_to_income_ratio, open_account_ratio, purpose, home_ownership, emp_length. B adds interest_rate, installment, sub_grade, verification_status. Availability of all A inputs at initial application is not established; loan amount may be approved amount. B is explicitly post-underwriting. Exclude post-outcome variables and structurally missing fields. Numeric invalid/nonfinite values converted to missing; categorical missing token and one-hot encoding fitted on training. Logistic uses median imputation and scaling; XGBoost uses native missing handling and dense encoding.

## Development and calibration
Compare logistic regression, baseline XGBoost and Optuna-tuned XGBoost for each feature set. Frozen optimized models use 425 and 991 boosting rounds, 44 and 84 encoded features respectively. Exact tuned hyperparameters and trial histories are not included in this evidence package; recover from local artifacts before claiming full reproducibility. Platt and isotonic compared using January–June 2014 for calibration fitting and July–December for evaluation; Platt selected by log loss for both. Validation was reused for model selection, so calibration evaluation is not fully independent. No test-label recalibration.

## Held-out 2015 performance
| Configuration | AUC | KS | Brier | Log loss | ECE |
|---|---:|---:|---:|---:|---:|
| logistic_model_a | 0.653649 | 0.221810 | 0.122547 | 0.404067 | 0.021787 |
| logistic_model_b | 0.677803 | 0.260418 | 0.121612 | 0.400194 | 0.031143 |
| xgboost_model_a | 0.664238 | 0.237625 | 0.121778 | 0.400658 | 0.020083 |
| xgboost_model_b | 0.684101 | 0.264283 | 0.121497 | 0.400017 | 0.036929 |
| optimized_xgboost_model_a | 0.664302 | 0.237964 | 0.121739 | 0.400528 | 0.019959 |
| optimized_xgboost_model_a_calibrated | 0.664302 | 0.237964 | 0.121643 | 0.400080 | 0.017666 |
| optimized_xgboost_model_b | 0.684547 | 0.265456 | 0.121344 | 0.399395 | 0.036057 |
| optimized_xgboost_model_b_calibrated | 0.684547 | 0.265456 | 0.120753 | 0.396929 | 0.028577 |

Observed charge-off rate 14.8836%; calibrated A mean 13.1469%, B 12.0260%. B underestimates by 2.8577 percentage points. B ECE falls from 0.036057 to 0.028577 (20.74% relative). A has lower ECE despite lower discrimination. B AUC improves 3.09 percentage points versus logistic A; this combines feature and algorithm changes. Optuna gains alone are small. AUC is moderate, not evidence of deployment readiness.

## Risk segmentation
Calibrated B highest decile observed rate 31.57%; lowest 3.13%; ratio 10.08x. Top three deciles capture 50.87% of observed charge-offs. Screening is retrospective and excludes some fully paid loans; it is not an estimate of causal losses avoided.

## Explainability
Native XGBoost exact TreeSHAP on 5,000 validation borrowers per model; best-iteration slicing. SHAP parser incompatibility with vector base score bypassed using native pred_contribs. Both additivity tests passed; maximum probability reconstruction error 6.56e-7. Group signed one-hot contributions before mean absolute importance. FICO leads A; interest rate leads B. Contributions explain raw log-odds, not calibrated probabilities or causal effects. Individual borrower explanations are excluded from publication.

## Stability and monitoring
69 PSI assessments (21 inputs + 2 raw scores across three reference/comparison pairs): 65 stable, 3 moderate, 1 significant. Train-to-test interest rate PSI 0.266016; verification status 0.180670. Score PSI A 0.002867, B 0.047950. All score comparisons below 0.10. Both models underestimate risk in all 12 test months on raw scores. Lower assigned rates may contribute to B drift; causal attribution is unverified. PSI is distribution monitoring, not proof of concept drift.

| Proposed control | Frequency | Warning | Critical |
|---|---|---|---|
| Feature/score PSI | Monthly | >=0.10 | >0.25 |
| AUC decline | Quarterly, matured cohorts | >=0.02 | >=0.05 |
| Absolute calibration gap | Quarterly, matured cohorts | >=0.01 | >=0.03 |
| ECE | Quarterly, matured cohorts | >=0.02 | >=0.04 |
| Critical data quality | Each batch | — | Any violation |
| Reconciliation | Each batch | — | Any discrepancy |

These are proposed project heuristics, not regulatory requirements. Investigate alerts, assess segment performance and data lineage, and require independent validation before any recalibration or release. No automated production monitoring is implemented.

## Risk register
| Risk | Severity | Mitigation / outstanding work |
|---|---|---|
| Temporal calibration drift | High | Matured-cohort monitoring; independent recalibration and evaluation |
| Underwriting dependency | High | Monitor pricing/verification changes; restrict B to post-underwriting context |
| Accepted-loan selection bias | High | Do not extrapolate to rejected applicants |
| Outcome availability | High | Establish point-in-time data and event dates |
| Target horizon mismatch | High | Define fixed-horizon default before regulatory use |
| Validation reuse | Medium | Separate tuning and calibration cohorts |
| Missing employment information | Medium | Monitor missingness and subgroup performance |
| Fairness untested | High | Appropriate fairness and legal review before use |
| SHAP misinterpretation | Medium | Explain attribution versus causation |

## Recommendation and change control
B is conditional analytical champion for post-underwriting ranking; A is challenger and candidate for earlier-stage assessment subject to feature availability. Neither is production-ready. Freeze test results; any new tuning or calibration requires a fresh independent evaluation. No actual lending decisions or deployment approvals were made.

## Evidence and reproducibility
See [aggregate results](docs/results/phase2/). Local scripts 12–20, feature configuration, environment versions and model artifacts are required for full reproduction. The package contains aggregate evidence, not raw data, individual scores or serialized models. Exact local scripts and dependency lock were not available for inspection during packaging. Phase 3 economic assumptions and results have been implemented as retrospective analytical simulations. See [STRATEGY_CARD.md](STRATEGY_CARD.md) for policy selection, profitability, stress testing and deployment limitations.

# Strategy Card - Credit Decision Economics

**Owner:** Suri Setty Vaishnavi
**Status:** Completed research prototype; not approved for production.
**Year:** 2026

## 1. Purpose

Translate calibrated credit risk probabilities into expected credit losses, risk-adjusted profitability, constrained lending policies and portfolio stress-testing outcomes.

This framework supports retrospective analytical research rather than production underwriting or regulatory provisioning.

## 2. Analytical Population

| Population | Loans | Originated exposure |
|---|---:|---:|
| Validation | 90,615 | $1.132B |
| Test | 282,787 | $3.621B |
| Total | 373,402 | $4.752B |

The population consists of historically accepted individual 36-month installment loans with selected resolved outcomes.

Calibrated XGBoost Model B provides the probability estimates. Its underwriting-dependent features restrict the framework to post-underwriting analysis.

## 3. Expected Credit Loss

ECL = PD x LGD x EAD

PD represents eventual charge-off probability, not fixed-horizon regulatory default probability.

Base LGD is assumed to be 60%, and initial EAD is assumed to be 70% of originated principal.

| Metric | Validation | Test |
|---|---:|---:|
| Mean predicted PD | 12.91% | 12.03% |
| Observed charge-off rate | 14.13% | 14.88% |
| Expected credit loss | $57.69M | $171.99M |

LGD and EAD are illustrative assumptions rather than empirically estimated models.

## 4. Risk-Adjusted Profitability

The profitability framework incorporates amortizing principal balances, contractual interest, funding costs, origination costs, servicing expenses and expected principal losses.

| Parameter | Assumption |
|---|---:|
| Annual funding cost | 5% |
| Origination cost | $100 |
| Monthly servicing cost | $5 |
| LGD | 60% |
| Target EAD factor | 70% |
| Contractual term | 36 months |
| Installment tolerance | $1 |

Default timing is approximated using the scheduled closing principal balance nearest the target EAD.

Funding costs use average monthly outstanding principal.

Expected profit = (1 - PD) x Profit if paid + PD x Profit if default

The metric represents undiscounted lifetime contribution rather than realized accounting profit.

| Metric | Validation | Test |
|---|---:|---:|
| Amortized ECL | $57.68M | $171.98M |
| Expected profit | $39.51M | $95.19M |
| Expected profit margin | 3.49% | 2.63% |

Principal, interest, expected profit and aggregate reconciliation checks passed.

119 installment discrepancies exceeding the defined tolerance were retained for investigation.

## 5. Credit Policy Optimization

Evaluated 1,645 candidate policies on validation data by varying maximum PD, minimum expected profit margin and relative PD uncertainty buffers.

Objective: maximize buffered expected lifetime profit subject to portfolio-level constraints.

### Guardrails

| Metric | Requirement |
|---|---:|
| Loan retention | >=60% |
| Exposure retention | >=60% |
| Mean buffered PD | <=12% |
| Buffered ECL rate | <=5% |
| Buffered profit margin | >=3% |

Fourteen candidate policies satisfied all validation constraints.

### Selected Policy

- Policy ID: 128
- Maximum PD: 23%
- Minimum expected profit margin: 0%
- PD buffer: 0%
- Selection population: Validation

All feasible validation policies used zero PD buffers. Robustness to probability uncertainty has therefore not been established.

The selected policy was frozen before test strategy evaluation.

## 6. Test Portfolio Evaluation

| Metric | Baseline | Selected policy |
|---|---:|---:|
| Retained loans | 282,787 | 160,489 |
| Loan retention | 100% | 56.75% |
| Exposure retention | 100% | 66.98% |
| Mean predicted PD | 12.03% | 11.42% |
| Observed charge-off rate | 14.88% | 15.70% |
| Expected credit loss | $171.98M | $108.53M |
| Expected profit | $95.19M | $100.83M |
| Expected profit margin | 2.63% | 4.16% |
| Observed-outcome profit proxy | $40.27M | $53.17M |

### Results

- Simulated expected profit increased by 5.92%.
- Aggregate expected credit loss decreased by 36.89%.
- Expected profit margin increased by 1.53 percentage points.
- Observed-outcome profit proxy increased by approximately 32.05%.

Aggregate ECL reductions partly reflect reduced portfolio exposure and do not represent causal losses avoided.

### Guardrail Failure

The selected policy passed all five validation guardrails but only four of five test guardrails.

Test loan retention of 56.75% failed the minimum 60% requirement.

The retained test population exhibited a calibration gap of approximately 4.28 percentage points.

The policy is not approved for deployment. No test-based threshold adjustment was performed.

## 7. Portfolio Stress Testing

Portfolio membership was frozen before applying economic shocks.

| Parameter | Base | Mild | Moderate | Severe |
|---|---:|---:|---:|---:|
| PD multiplier | 1.00 | 1.10 | 1.25 | 1.50 |
| LGD | 60% | 65% | 75% | 85% |
| Target EAD | 70% | 75% | 80% | 90% |
| Funding rate | 5% | 6% | 7% | 9% |
| Monthly servicing | $5 | $5.50 | $6 | $7 |
| Origination cost | $100 | $100 | $110 | $125 |

### Test Expected Profit

| Scenario | Baseline | Selected policy |
|---|---:|---:|
| Base | $95.19M | $100.83M |
| Mild | -$16.48M | $28.43M |
| Moderate | -$171.28M | -$71.00M |
| Severe | -$462.03M | -$258.33M |

The selected portfolio remains profitable under mild stress but incurs losses under moderate and severe stress.

Absolute severe scenario losses are approximately 44.1% lower, reflecting both portfolio selection and reduced exposure.

These scenarios are illustrative economic assumptions, not macroeconomic forecasts.

## 8. Sensitivity and Reverse Stress Testing

Evaluated six individual economic parameters, 56 joint PD-funding combinations and three reverse stress dimensions.

| Break-even parameter | Baseline | Selected policy |
|---|---:|---:|
| Relative PD multiplier | 1.493 | 1.828 |
| Annual funding rate | 6.75% | 7.75% |
| LGD | 93.21% | No crossing up to 100% |

Each reverse stress threshold varies one parameter while holding other assumptions constant.

Combined economic shocks can produce losses before individual thresholds are reached.

These are simulated economic break-even thresholds, not regulatory solvency limits.

## 9. Portfolio Concentration

Credit grades B and C account for approximately 73.5% of selected-portfolio negative contribution under severe test stress.

Debt consolidation and credit card refinancing account for approximately 86.5%.

Concentration assessment should consider both absolute financial exposure and normalized risk metrics.

Small segment populations require additional caution.

## 10. Proposed Monitoring Controls

| Control | Frequency | Investigation trigger |
|---|---|---|
| Loan retention | Daily | Below 60% |
| Exposure retention | Daily | Below 60% |
| Mean predicted PD | Daily | Above 12% |
| ECL rate | Weekly | Above 5% |
| Expected profit margin | Weekly | Below 3% |
| Funding headroom | Weekly | Below 100 bps |
| Mild stress profitability | Monthly | Negative |
| Feature or score PSI | Monthly | Above 0.25 |
| Absolute calibration gap | Matured cohorts | Above 3 percentage points |

These are proposed analytical controls rather than regulatory requirements.

Automated production monitoring has not been implemented.

## 11. Risk Register

| Risk | Required action |
|---|---|
| Temporal calibration deterioration | Independent recalibration and evaluation |
| Policy retention failure | Reassess constraints using fresh data |
| Assumed LGD and EAD | Develop empirical exposure and recovery models |
| Accepted-loan selection bias | Restrict conclusions to observed population |
| Underwriting feature dependency | Establish decision-time feature availability |
| Validation reuse | Introduce independent policy evaluation cohorts |
| Zero PD uncertainty buffer | Evaluate robust optimization |
| Simplified default timing | Incorporate observed event and recovery timing |
| Excluded economic costs | Incorporate capital, taxes and prepayment |
| Fairness not established | Conduct appropriate fairness and legal review |

Observed-outcome profit applies assumed economics to historical outcomes and is not realized historical profit.

No actual credit approvals, customer interventions or financial benefits were generated.

## 12. Reproducibility

Execute the following scripts after completing Phase 2:

- scripts/21_expected_credit_loss.py
- scripts/22_risk_adjusted_profitability.py
- scripts/23_credit_decision_strategy.py
- scripts/24_portfolio_stress_testing.py

Aggregate analytical evidence and assumptions are maintained in docs/results/phase3/.

Loan-level records, individual scores, decision records and exception exports remain local.

See [MODEL_CARD.md](MODEL_CARD.md) for predictive model development and validation.

## 13. Final Recommendation

Retain the selected policy as a research benchmark rather than a deployment candidate.

Prioritize probability calibration, independent policy validation, portfolio volume stability, empirical loss estimation, concentration constraints and stress-aware optimization before considering operational use.

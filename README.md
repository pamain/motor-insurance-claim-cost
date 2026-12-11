# Predicting Motor Insurance Claim Costs

Author: Maina Macharia

## Business question

How much should an insurer charge each motor policyholder to cover claims, and can a policy's characteristics separate cheap risks from expensive ones?

## Summary

* Built a pricing model on 668,896 French motor third party liability policies, splitting the problem the way insurers do: how often a policy claims (frequency) and how much an average claim costs (severity).
* **Frequency is predictable.** Gradient boosting with a Poisson loss removed 6.46% of the baseline deviance on unseen policies, against 4.09% for Poisson regression.
* **Severity is not.** With the inputs available, severity models did slightly worse than predicting one average cost per claim, so the price rests on the frequency model.
* **The pricing model separates risks well.** On 133,780 unseen policies, the most expensive tenth cost 403 per policy year and the cheapest tenth cost 53, a factor of 7.58, and the predicted prices followed the same shape.
* A flat price of about 139 would overcharge the safest tenth by about 2.6 times and undercharge the riskiest tenth by about 2.9 times.
* The result held when 288 more low ID policies were removed as a sensitivity check.

## Data

The data is the French Motor Third Party Liability dataset (freMTPL2), originally published in the CASdatasets R package by Christophe Dutang and Arthur Charpentier. I loaded it from OpenML (dataset IDs 41214 for policies and 41215 for claims).

* **Policies table:** 678,013 policies with the claim count, the exposure (the fraction of a year the policy was observed), and risk details: vehicle power, vehicle age, driver age, bonus malus level (the French no claims discount scale), vehicle brand, fuel type, area, population density and region.
* **Claims table:** 26,639 claims with the cost of each, linked to policies by policy ID.

Reference: A. Noll, R. Salzmann and M. V. Wuthrich (2020), Case study: French motor third party liability claims, doi:10.2139/ssrn.3164764.

The data is downloaded by the notebook, so it is not stored in this repository.

## Approach

### 1. Data quality and cleaning

* No missing values in either table.
* **Policies with unreliable claim counts removed.** For 9,117 policies the claim count disagrees with the claims table, and 195 claims belong to policies that are missing from the policies table. I removed the mismatched policies. Their cost cannot be known, and treating them as zero cost would push prices down. 97.1% of them have a policy ID of 24,500 or lower, a known problem range for this dataset.
* **Large claims capped at 100,000.** Claim amounts are extremely skewed (median 1,172, maximum 4.08 million). Capping affected 42 claims.
* **Extreme inputs capped:** exposure at 1 year, vehicle age at 20, driver age at 90, bonus malus at 150 and vehicle power at 9. Density was converted to a logarithm and area was coded 1 to 6.

After cleaning: 668,896 policies, 24,943 with at least one claim (3.73%), 353,754 years of exposure, a total claim cost of 49,301,653, an average cost per claim of 1,864.5 and an average cost per policy year (the pure premium) of 139.4.

### 2. Inputs (38)

Six numeric inputs (vehicle power, vehicle age, driver age, bonus malus, log density, area), fuel type, 10 vehicle brand columns and 21 region columns.

### 3. Train and test split

An 80/20 random split with `random_state=42`: 535,116 training policies and 133,780 test policies. The claim rate differs slightly between the parts (0.0744 claims per year in training, 0.0763 in testing).

### 4. Models

* **Frequency:** claims per year of exposure, weighted by exposure. Baseline (one rate for everyone), Poisson regression, and gradient boosting with a Poisson loss. Scored with the Poisson deviance (lower is better).
* **Severity:** average cost per claim among policies with claims, weighted by claim count. Baseline, Gamma regression, and gradient boosting with a Gamma loss. Scored with the Gamma deviance.
* **Pure premium:** predicted frequency times the average cost per claim, scored with the Tweedie deviance (power 1.9).

## Results

### Frequency

| Model | Test deviance | Share of baseline removed |
|---|---|---|
| Baseline (same rate for everyone) | 0.4890 | 0% |
| Poisson regression | 0.4690 | 4.09% |
| Gradient boosting (Poisson loss) | 0.4574 | 6.46% |

A few percent is normal for claim frequency, because most accidents are chance. Gradient boosting beating the linear model shows that interactions between inputs carry real signal.

### Severity

| Model | Test deviance | Share of baseline removed |
|---|---|---|
| Baseline (average cost per claim, 1,866.0) | 1.3252 | 0% |
| Gamma regression | 1.3317 | -0.49% |
| Gradient boosting (Gamma loss) | 1.3323 | -0.54% |

On 5,109 test policies with claims, neither model beat the baseline. Cost per claim varied very little across driver age, bonus malus, vehicle age or area groups, so I priced with a single average cost per claim. This is a finding about the data, not a modeling failure.

### Pure premium

| Model | Test deviance | Share of baseline removed |
|---|---|---|
| Baseline (one price, 138.7) | 34.19 | 0% |
| Poisson frequency times average cost | 33.78 | 1.19% |
| Gradient boosting frequency times average cost | 33.57 | 1.81% |

The improvement looks small because this measure is dominated by a few very large claims nobody can predict. The decile test is more informative. I sorted the test policies by predicted price, split them into 10 groups of equal exposure, and compared the predicted cost per policy year with the actual cost:

| Risk group (1 is cheapest) | Predicted | Actual |
|---|---|---|
| 1 | 55 | 53 |
| 2 | 72 | 103 |
| 3 | 83 | 66 |
| 4 | 94 | 73 |
| 5 | 104 | 97 |
| 6 | 115 | 108 |
| 7 | 129 | 140 |
| 8 | 151 | 165 |
| 9 | 196 | 211 |
| 10 | 386 | 403 |

![Predicted against actual cost per policy year](images/pure_premium_deciles.png)

The ends are well calibrated and the actual cost rises by a factor of 7.58 from the cheapest to the most expensive group. The middle groups are noisy (group 2 cost more than group 3), which looks like sampling noise, since each group holds only about 500 claims.

## What drives claims

![Claim frequency by driver age and bonus malus](images/claim_frequency.png)

Drivers aged 18 to 25 claim at 0.149 claims per year against 0.061 for drivers over 65, about 2.5 times as often. Bonus malus is stronger: 0.052 at level 50 against 0.354 above 100, about 6.8 times higher. Average cost per claim stayed between about 1,500 and 2,200 across all of these groups, so differences in price come almost entirely from how often people claim.

I measured permutation importance for the frequency model on a sample of 30,000 test policies:

| Input | Increase in deviance when shuffled |
|---|---|
| BonusMalus | 0.0499 |
| DrivAge | 0.0072 |
| LogDensity | 0.0057 |
| VehAge | 0.0045 |
| region R91 | 0.0043 |
| VehBrand B12 | 0.0028 |
| VehPower | 0.0021 |
| fuel type regular | 0.0006 |

![Frequency model importance](images/frequency_importance.png)

Bonus malus is by far the most important input, about seven times the next one.

## Sensitivity check

The policies with unreliable claim counts sit mostly in the low ID range, so I repeated the analysis after also removing every policy with an ID of 24,500 or lower (288 more policies). Gradient boosting removed 6.50% of the baseline deviance instead of 6.46%, and the most expensive group cost 7.25 times the cheapest instead of 7.58. The cleaning decision does not drive the result.

## Limitations

* **The data is a subset of the portfolio.** The removed policies all had a recorded claim, so the share of policies with a claim fell from 5.02% to 3.73%. The frequency and prices here apply to the cleaned subset, not to every policy in the file.
* **Bonus malus reflects past claims.** It summarizes a driver's claims history, so part of what the model learns is "people who claimed before claim again". That is legitimate for pricing a renewal, but the model would be weaker for a new customer with no history.
* **Severity is not predicted.** The price uses one average cost per claim, so it cannot tell a policy likely to have an expensive claim from one likely to have a cheap claim. Some claim amounts are fixed amounts set by a French industry convention.
* **Large claims were capped at 100,000** and a handful of very large claims dominate real portfolios, so total costs here are understated.
* **The middle risk groups are noisy,** and results come from a single random split with default model settings, so the numbers would shift a little with another split.
* **This is a pure premium.** It covers expected claim costs only, and does not include expenses, profit, taxes or reinsurance. The data covers French third party liability motor insurance in about one year, so it may not transfer to other markets or coverages.

## Possible next steps

* Tune the gradient boosting model and repeat the split several times to measure how much results move.
* Fit a Tweedie model directly on cost per policy year and compare it with frequency times severity.
* Look for severity signal in inputs that are not in this data, such as the type of accident or the injury.
* Test the pricing model on a different year of policies.

## How to reproduce

1. Run the notebook from top to bottom. The first cell downloads both tables from OpenML and saves local copies. All random steps use `random_state=42`.
2. The final model is saved as `claims_pricing_model.joblib`. It holds the frequency model, the list of its 38 input columns and the average cost per claim. To price a policy, predict its claims per year with the frequency model, multiply by the average cost per claim (1,866.0), and multiply by the exposure in years. The input columns must be prepared exactly as in the notebook.

## Tools

Python, pandas, NumPy, scikit-learn, matplotlib, joblib

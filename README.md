# credit-scoring-construction-firms

Predicting the failure of French construction firms from their tax-return accounts, in R.

This is my take-home exam for the Scoring course of the M2 Economics of Global Risks at Toulouse School of Economics (2026-2027). The analysis is one Quarto document, `scoring_take_home_final.qmd`. Its rendered output, with all tables and figures, is at https://paul-elie-cros.github.io/credit-scoring-construction-firms/ (the file is `docs/index.html`).

## Data

One row is a firm and its accounts for one fiscal year. The target `Y` is 1 if the firm opened an insolvency procedure (reorganisation, liquidation or safeguard) within about three years after its accounts became public. The accounts come from INPI open data, the judgments from BODACC and the company information from Sirene. Failing firms are over-represented on purpose, so the models output risk scores and not true default probabilities.

| cohort | role | firms | failures |
|---|---|---|---|
| 2021 | training | 4,046 | 947 |
| 2022 | testing | 2,913 | 643 |

Training and testing are two different years, as they would be in a bank: every choice (ratio treatment, lambda, number of trees) is made on 2021 only and 2022 is used once at the end.

The data belong to the course, so they are not in this repository. To run the document, put `exam_data.csv` and `exam_boxes_dictionary.csv` next to the `.qmd` file.

## What the document does

1. **Ratios.** Computes 14 financial ratios from the tax-return boxes and checks them against three reference firms (all 19 values match). Looks at each ratio by decile of failure rate, and adds three ratios of my own, all divided by total assets: cash, tax and social security liabilities, and financial debt.
2. **Baseline.** Ranks the raw ratios by AUC, then fits a logistic regression on 8 ratios chosen by cross-validation on 2021.
3. **Lasso.** `cv.glmnet`, then the same selection coded by hand with a hold-out split and with K-fold, to compare the two.
4. **Trees and boosting.** A shallow and a deep tree, learning curves for XGBoost, the number of trees chosen by cross-validation, and boosted stumps.
5. **Comparison.** All models on the 2022 firms, with DeLong tests between neighbouring models.

## Results

Test AUC on the 2022 cohort:

| model | test AUC |
|---|---|
| Shallow tree (4 leaves) | 0.666 |
| Deep tree (120 leaves) | 0.715 |
| Baseline logistic regression | 0.750 |
| Lasso, lambda.1se (8 variables) | 0.762 |
| Lasso, lambda.min (22 variables) | 0.770 |
| Logistic regression with natural splines | 0.777 |
| Monotone boosted stumps | 0.787 |
| Boosted stumps | 0.789 |
| Boosting, depth 3 | 0.801 |

A few things I found along the way:

- **Negative denominators matter.** 1,115 training firms (27.6%) have a negative or zero denominator in at least one ratio, and they fail much more often (38.2% against 17.8%). Dropping them would throw away the riskiest firms. Instead I send the ratio to `+Inf` when equity is negative, then winsorise at the 1st and 99th percentiles learned on 2021. The univariate AUC of `debt_to_equity` goes from 0.539 to 0.685, `interest_cover` from 0.538 to 0.645 and `repayment_capacity` from 0.561 to 0.645.
- **My own ratios help.** Adding them to five INPI ratios raises the cross-validated AUC of the baseline by 2.4 points.
- **A single hold-out split is unstable.** On 30 different 80/20 splits the selected lambda jumps between 0.0002 and 0.048, while the by-hand K-fold gives exactly the `cv.glmnet` lambda.
- **Where the gain comes from.** Beyond the Lasso, the free shape of each ratio brings about 2.0 AUC points on the test set and interactions between ratios add about 1.1.
- **Choice for a bank.** Depth-3 boosting has the best AUC and beats free stumps significantly (DeLong p < 0.001). Monotone boosted stumps or the spline logistic keep most of the gain with no opaque interactions and a sensible direction for every ratio, and monotone stumps are not significantly worse than free stumps (p = 0.10).

## Running it

```r
install.packages(c("tidyverse", "pROC", "glmnet", "rpart", "rpart.plot",
                   "xgboost", "knitr"))
```

```bash
quarto render scoring_take_home_final.qmd
```

## Limits

- One training year and one testing year. Performance in a different economic cycle is not tested.
- Failures are over-sampled, so the predicted probabilities are around 22% on average. They would need recalibration to the real failure rate before being used as PDs.
- I only compare models on AUC. Calibration, cost-sensitive thresholds and stability of the ratios over time are not studied.

Paul Cros, Toulouse School of Economics

MIT licence.

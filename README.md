# USTA: a careful baseline from one CSV

[![tests](https://github.com/MHKhan50/usta-automl-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/MHKhan50/usta-automl-agent/actions/workflows/tests.yml)

*Usta* is a master craftsman in Turkish (*ustad* in Urdu). USTA does the first day of a modelling project the way a
careful data scientist would, and writes it down: profile the data, find columns that would leak the answer, choose
an honest split, compare baselines with cross-validation, score the best one once on held-out data with a
confidence interval, and show which features matter.

```bash
python examples/make_examples.py                                # from scikit-learn's bundled datasets
usta examples/breast_cancer.csv --target benign
usta examples/diabetes.csv --target target --group patient_id   # no patient on both sides of the split
usta visits.csv --target no_show --time appointment_date        # the latest visits become the test set
```

## What it checks, in order

| Step | What happens |
|---|---|
| Profile | types, missing values, unique counts; classification or regression from the target |
| Leakage | constant columns, ID-like columns, copies of the target, a category that maps one-to-one to the target, a number that alone separates the classes (AUC > 0.995) or correlates above 0.995: reported and left out, with the reason |
| Split | stratified, by group (`--group`) or by time (`--time`), chosen before any model is fitted |
| Baselines | dummy, linear (logistic or ridge), random forest, gradient boosting, each in one pipeline with imputation, scaling and one-hot encoding fitted on training folds only |
| Test | the best model by CV, scored once; 95% bootstrap intervals; permutation importance |

## Example

`breast_cancer.csv` is scikit-learn's Wisconsin breast-cancer data with three planted problems: a record ID, a
constant `site` column, and `review_outcome`, a text copy of the label. USTA leaves all three out and says why.
Logistic regression is best by CV (ROC AUC 0.995 ± 0.004); on the 114 test cases it scores ROC AUC 0.993
[0.976, 1.000], balanced accuracy 0.981 [0.950, 1.000]. Without the leakage check, `review_outcome` would have given
a perfect and meaningless score.

![Baselines and feature importance](figures/breast_cancer_report.png)

## Limits

- Baselines, not tuned models: the point is a trustworthy starting score and a list of data problems.
- The leakage rules catch the common cases; a leak hidden in a combination of columns needs domain knowledge.
- Permutation importance spreads credit across correlated features.

## Development

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ruff check src tests examples && pytest -q
```

## Authors

**Muzammal Hussain** — Software engineer, data scientist and AI researcher based in Glasgow, United Kingdom
(ORCID: 0009-0001-2570-5686).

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

## Full analysis and more

```bash
usta full examples/breast_cancer.csv --target benign --fair site --tune --urdu   # everything below, in out/
usta clean data.xlsx                                   # cleaning report and a cleaned copy
usta drift train.csv new_month.parquet                 # what changed (PSI per column); exit 1 on a real shift
usta forecast sales.csv --time week --target sales --horizon 12
usta predict out/model.joblib new.csv                  # score new rows with the saved model
usta serve out/model.joblib                            # POST JSON records to http://127.0.0.1:8791/predict
usta notebook data.csv --target y --kaggle mhkhan50/usta-baseline --dataset mhkhan50/my-data
```

| Part | What it does |
|---|---|
| Files | CSV, Excel, Parquet (with pyarrow), JSON and JSON Lines |
| Cleaning | duplicates, spaces, placeholders like "NA" or "?", numbers stored as text, mixed capitals, far outliers, impossible negatives; every change listed |
| Drift | population stability index per column (under 0.1 stable, above 0.25 a real shift), new and missing columns |
| Tuning | random search for gradient boosting, cross-validated on training data only; says plainly when tuning did not help |
| Classes | class shares and the F1-best threshold chosen on training folds, then checked once on the test set |
| Calibration | expected calibration error before and after isotonic calibration, with a reliability chart |
| Fairness | per-group size, selection rate, true- and false-positive rates (or error), and the ratio to the best group |
| Explanations | per-row: how far each feature moves the prediction when set to a typical value (a SHAP-style approximation) |
| Error slices | the feature ranges and categories where the model is worst |
| Forecasting | gradient boosting on step changes, backtested against the seasonal-naive forecast; the naive one is used if it wins |
| Outputs | model card, saved model, a notebook that reruns the analysis, Kaggle `kernel-metadata.json`, a Roman Urdu summary |

## Easy start (no terminal needed)

1. Download this repository (green **Code** button → **Download ZIP**) and unzip it, or clone it.
2. On a Mac, double-click **`start.command`** (the first time, right-click → Open, because it was downloaded).
   On Windows or Linux, run `python -m usta.ui` after `pip install -e .`.
3. A page opens in your browser. Pick the task, choose your files, press **Run**. The result and every file it
   writes appear on the page, with download links.

The page runs only on your computer and needs the private link printed in the window; nothing is uploaded anywhere.
It is built from the command line, so it always offers exactly what the tool can do.

## What it checks, in order

| Step | What happens |
|---|---|
| Profile | types, missing values, unique counts; classification or regression from the target |
| Leakage | constant columns, ID-like columns, copies of the target, any single column that alone predicts the target almost perfectly (a shallow tree on that column scores balanced accuracy ≥ 0.98 in cross-validation; rank correlation ≥ 0.98 for regression), so a leak survives a renamed copy, a transform or a category that names the outcome: reported and left out, with the reason |
| Split | stratified, by group (`--group`) or by time (`--time`), chosen before any model is fitted |
| Baselines | dummy, linear (logistic or ridge), random forest, gradient boosting, each in one pipeline with imputation, scaling and one-hot encoding fitted on training folds only |
| Test | the best model by CV, scored once; 95% bootstrap intervals; permutation importance |

## How well the leakage check works

Measured by `eval/leak_bench.py` (16 seconds on a laptop): leaks of five kinds planted one at a time into five real
datasets bundled with scikit-learn, 10 seeds each (440 runs). Every honest column is a chance for a false alarm.

| Leak planted | Caught (v0.1 check) | Caught (now) | Held-out sets |
|---|---|---|---|
| exact copy under another name | 100% | 100% | 100% |
| increasing transform of the target (e.g. the score a label was cut from) | 20% | **100%** | 100% |
| copy with 1% of values corrupted | 30% | **100%** | 100% |
| copy with 5% corrupted | 0% | 40% | 35% |
| copy with 15% corrupted | 0% | 0% | 0% |
| unique row number | 100% | 100% | 100% |
| category naming the outcome | 100% | 100% | 100% |
| **honest columns dropped (false alarms)** | 0% | **0%** | **0%** |

The v0.1 check used linear correlation and a two-class AUC, so it missed curved transforms and most leaks in
multi-class targets. The check was then rebuilt and its threshold chosen on these five datasets; the *held-out*
column comes from two synthetic sets with very strong but honest features (class separation 2.5, low noise), never
used while choosing it (170 runs). A leak that is only 85% accurate is not caught: at that point it looks like a
very good feature, and only domain knowledge can tell the two apart.

![Leak detection by kind and by corruption](figures/leak_bench.png)

## Example

`breast_cancer.csv` is scikit-learn's Wisconsin breast-cancer data with three planted problems: a record ID, a
constant `site` column, and `review_outcome`, a text copy of the label. USTA leaves all three out and says why.
Logistic regression is best by CV (ROC AUC 0.995 ± 0.004); on the 114 test cases it scores ROC AUC 0.993
[0.976, 1.000], balanced accuracy 0.981 [0.950, 1.000]. Without the leakage check, `review_outcome` would have given
a perfect and meaningless score.

![Baselines and feature importance](figures/breast_cancer_report.png)

## Limits

- Baselines, not tuned models: the point is a trustworthy starting score and a list of data problems.
- The leakage check looks at one column at a time. A leak spread over a combination of columns, or a copy with more
  than about 5% of its values changed, is not caught (see the table above).
- The benchmark plants synthetic leaks into public datasets; real leaks (a discharge code, a post-event timestamp)
  can be subtler.
- Permutation importance spreads credit across correlated features.

## Development

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ruff check src tests examples eval && pytest -q
python eval/leak_bench.py                 # leakage benchmark, about 16 seconds
```

## Write-up: Methods and Results draft, and a plain-language explanation

```bash
usta write data.csv --target outcome --name "the clinic referral data"
usta write data.csv --target outcome --model qwen2.5:7b     # a local model rewords the plain explanation
```

- `methods_results.md`: Methods (data, split, preprocessing, models, cross-validation, bootstrap intervals,
  permutation importance) and Results (the cross-validation table, the test scores with 95% intervals, the
  baseline, the top features), with every number taken from the run, plus limitations to keep or edit. It is a
  draft for the author to check and rewrite in their own words.
- `plain_explanation.md`: the result for someone with no statistics background. With `--model`, a local Ollama
  model may reword it, and its text is kept only if every number in it appears in the run's facts; if it adds a
  number, or Ollama is not running, the fixed wording is used.

## Text and image columns

USTA finds free-text columns (notes, descriptions, reviews) and columns of image file paths, and turns them into
numbers the models can use. Such columns are unique row by row, so they are not dropped as IDs.
- **Text:** TF-IDF of words and word pairs, reduced to 64 numbers. Set `USTA_TEXT_EMBEDDER=all-MiniLM-L6-v2` to
  use sentence embeddings (needs `sentence-transformers`).
- **Images:** colour histograms, brightness, contrast and size, with nothing to download. Set
  `USTA_IMAGE_EMBEDDER=clip-ViT-B-32` to use CLIP image embeddings.


## Use it as an MCP server

MCP (Model Context Protocol) is the open standard agents and AI apps use to find and call each other's tools.
`usta-mcp` (or `python -m usta.mcp_server`) starts USTA as an MCP server over stdio, with no extra packages:
its commands become tools that MUAVİN, other agents, or any MCP client can call. Commands that serve, send, publish
or delete are not offered, so a person still takes those steps. A client configuration looks like:

```json
{"mcpServers": {"usta": {"command": "usta-mcp"}}}
```

## Authors

**Muzammal Hussain** — Software engineer, data scientist and AI researcher based in Glasgow, United Kingdom
(ORCID: 0009-0001-2570-5686).

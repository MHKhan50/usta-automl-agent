# Changelog

## Unreleased

- MCP server (`usta-mcp`): the agent's commands as tools for other agents and MCP clients.
- Text and image columns: TF-IDF or sentence embeddings for free text, image statistics or CLIP for image paths; such columns are no longer dropped as IDs.

All notable changes to this project, newest first.

## 2026-12-31

- Methods and Results draft from a run, and a plain-language explanation checked against the run's numbers
- CI: test dependencies, lint and README example formatting for the current ruff

## 2026-12-30

- Full analysis: Excel/Parquet/JSON input, cleaning report, drift, tuning, class thresholds, calibration, fairness by group, per-row explanations, error slices, time-series forecasting with a backtest, model card, saved model with prediction server, notebook and Kaggle files, Roman Urdu summary
- Easy start: a local web page for every command, and a double-click start file
- 0.2: rank-based single-column leakage check, measured on five real datasets and a held-out set
- USTA 0.1: profile, leakage checks, honest splits, CV baselines, one test score with intervals, report

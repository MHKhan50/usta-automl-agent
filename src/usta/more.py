"""More of a careful data scientist's routine: read Excel and Parquet, a cleaning report, drift between two files,
tuning, class imbalance and thresholds, calibration, fairness by group, per-row explanations, error slices,
time-series forecasting with a backtest, a model card, a notebook (and Kaggle push files), a saved model with a
small prediction server, and a summary in Roman Urdu.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import f1_score, mean_absolute_error
from sklearn.model_selection import KFold, RandomizedSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from .core import Report, preprocessor, task_of

BLUE, YELLOW, GREEN, RED = "#1F5AA6", "#F2B705", "#5BAE5B", "#D62828"


# --------------------------------------------------------------------------- reading

def load(path: Path, sheet: str | int = 0) -> pd.DataFrame:
    s = Path(path).suffix.lower()
    if s in (".xlsx", ".xlsm", ".xls"):
        return pd.read_excel(path, sheet_name=sheet)
    if s == ".parquet":
        try:
            return pd.read_parquet(path)
        except ImportError as e:
            raise SystemExit("reading Parquet needs pyarrow: pip install pyarrow") from e
    if s in (".json", ".jsonl"):
        return pd.read_json(path, lines=s == ".jsonl")
    if s == ".tsv":
        return pd.read_csv(path, sep="\t")
    return pd.read_csv(path, sep=None, engine="python") if s == ".txt" else pd.read_csv(path)


# --------------------------------------------------------------------------- cleaning

def _texty(s: pd.Series) -> bool:
    return s.dtype == object or pd.api.types.is_string_dtype(s)


def cleaning(df: pd.DataFrame) -> tuple[list[str], pd.DataFrame]:
    """Problems a person should look at before modelling, and a cleaned copy (duplicates removed, text trimmed,
    numbers stored as text converted, obvious placeholder values made missing). Nothing is guessed silently:
    every change is in the list."""
    notes, out = [], df.copy()
    d = int(out.duplicated().sum())
    if d:
        notes.append(f"{d} exact duplicate rows removed")
        out = out.drop_duplicates()
    for c in out.columns:
        s = out[c]
        if _texty(s):
            stripped = s.astype("string").str.strip()
            if (stripped != s.astype("string")).fillna(False).any():
                notes.append(f"{c}: spaces around values trimmed")
                out[c] = stripped.astype(object).where(stripped.notna(), np.nan)
                s = out[c]
            low = s.dropna().astype(str).str.lower()
            ph = low.isin(["na", "n/a", "null", "none", "-", "?", "missing", "unknown", ""])
            if ph.any():
                notes.append(f"{c}: {int(ph.sum())} placeholder values ('NA', '?', '-', …) made missing")
                out.loc[ph[ph].index, c] = np.nan
                s = out[c]
            num = pd.to_numeric(s.dropna().astype(str).str.replace(",", "", regex=False), errors="coerce")
            if len(num) and num.notna().mean() >= 0.95:
                bad = int(num.isna().sum())
                notes.append(f"{c}: numbers stored as text converted" + (f"; {bad} values could not be read" if bad
                                                                          else ""))
                out[c] = pd.to_numeric(s.astype(str).str.replace(",", "", regex=False), errors="coerce").where(
                    s.notna())
                s = out[c]
            elif len(s.dropna()) and s.dropna().astype(str).str.match(r"^\d{4}-\d{2}-\d{2}|^\d{1,2}/\d{1,2}/\d{2,4}"
                                                                      ).mean() > 0.9:
                notes.append(f"{c}: looks like dates; pass --time {c} for a time split or make date features")
            if _texty(s):
                cases = s.dropna().astype(str)
                if cases.str.lower().nunique() < cases.nunique():
                    notes.append(f"{c}: same value in different capitals (e.g. 'Male'/'male')")
                if cases.nunique() > 0.5 * len(cases) and len(cases) > 50:
                    notes.append(f"{c}: {cases.nunique()} distinct values: free text or an ID?")
        if pd.api.types.is_numeric_dtype(out[c]):
            x = out[c].dropna()
            if len(x) >= 20:
                q1, q3 = x.quantile([0.25, 0.75])
                iqr = q3 - q1
                far = int(((x < q1 - 3 * iqr) | (x > q3 + 3 * iqr)).sum()) if iqr > 0 else 0
                if far:
                    notes.append(f"{c}: {far} values far outside the usual range (beyond 3×IQR); check, not removed")
            if any(k in c.lower() for k in ("age", "price", "count", "weight", "height", "qty")) and (x < 0).any():
                notes.append(f"{c}: {int((x < 0).sum())} negative values where none are expected")
        miss = out[c].isna().mean()
        if miss > 0.3:
            notes.append(f"{c}: {miss:.0%} missing")
    return notes, out


# --------------------------------------------------------------------------- drift

def psi(a: pd.Series, b: pd.Series, bins: int = 10) -> float:
    """Population stability index: under 0.1 stable, 0.1–0.25 some change, above 0.25 a real shift."""
    a, b = a.dropna(), b.dropna()
    if pd.api.types.is_numeric_dtype(a):
        edges = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
        if len(edges) < 3:
            return 0.0
        edges[0], edges[-1] = -np.inf, np.inf
        pa = np.histogram(a, edges)[0] / len(a)
        pb = np.histogram(b, edges)[0] / max(len(b), 1)
    else:
        cats = sorted(set(a.astype(str)) | set(b.astype(str)))
        pa = a.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
        pb = b.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    pa, pb = np.clip(pa, 1e-4, None), np.clip(pb, 1e-4, None)
    return float(np.sum((pb - pa) * np.log(pb / pa)))


def drift(old: pd.DataFrame, new: pd.DataFrame) -> list[dict]:
    rows = []
    for c in old.columns:
        if c not in new.columns:
            rows.append({"column": c, "psi": None, "level": "missing in the new data"})
            continue
        v = psi(old[c], new[c])
        rows.append({"column": c, "psi": round(v, 3),
                     "level": "shift" if v > 0.25 else "some change" if v > 0.1 else "stable",
                     "missing_old": round(float(old[c].isna().mean()), 3),
                     "missing_new": round(float(new[c].isna().mean()), 3)})
    for c in new.columns:
        if c not in old.columns:
            rows.append({"column": c, "psi": None, "level": "new column"})
    return sorted(rows, key=lambda r: -(r["psi"] or 0))


# --------------------------------------------------------------------------- tuning, imbalance, calibration

def tune(r: Report, iters: int = 25, seed: int = 17) -> dict:
    """Random search over gradient-boosting settings, cross-validated on the training part only, then one score
    on the test set. Reports whether tuning beat the untuned best model at all."""
    task = r.profile.task
    est = (HistGradientBoostingClassifier(random_state=seed) if task == "classification"
           else HistGradientBoostingRegressor(random_state=seed))
    pipe = Pipeline([("prep", preprocessor(r.X_train)), ("model", est)])
    space = {"model__learning_rate": [0.02, 0.05, 0.1, 0.2], "model__max_depth": [None, 3, 5, 8],
             "model__max_leaf_nodes": [15, 31, 63], "model__min_samples_leaf": [10, 20, 40],
             "model__l2_regularization": [0.0, 0.1, 1.0]}
    cv = (StratifiedKFold(5, shuffle=True, random_state=seed) if task == "classification"
          else KFold(5, shuffle=True, random_state=seed))
    search = RandomizedSearchCV(pipe, space, n_iter=iters, scoring=r.scoring, cv=cv, random_state=seed, n_jobs=-1)
    search.fit(r.X_train, r.y_train)
    test = search.score(r.X_test, r.y_test)
    return {"best_params": {k.split("__")[1]: v for k, v in search.best_params_.items()},
            "cv": round(float(search.best_score_), 4), "untuned_cv": round(r.cv[r.best][0], 4),
            "test": round(float(test), 4), "scoring": r.scoring, "model": search.best_estimator_,
            "helped": bool(search.best_score_ > r.cv[r.best][0] + r.cv[r.best][1] / 2)}


def imbalance(r: Report) -> dict:
    """Class shares, and the decision threshold that gives the best F1 on out-of-fold training predictions
    (chosen without the test set), with what it does on the test set."""
    y = np.asarray(r.y_train)
    shares = {str(r.labels[k]) if r.labels else str(k): round(float(v), 3)
              for k, v in pd.Series(y).value_counts(normalize=True).sort_index().items()}
    out = {"shares": shares, "ratio": round(max(shares.values()) / max(min(shares.values()), 1e-9), 1)}
    if len(shares) != 2:
        return out
    oof = cross_val_predict(_clone(r.pipe), r.X_train, y, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                            method="predict_proba")[:, 1]
    grid = np.linspace(0.05, 0.95, 91)
    f1s = [f1_score(y, oof >= t, zero_division=0) for t in grid]
    t = float(grid[int(np.argmax(f1s))])
    p = r.pipe.predict_proba(r.X_test)[:, 1]
    yt = np.asarray(r.y_test)
    out.update({"threshold": round(t, 2), "f1_at_0.5": round(f1_score(yt, p >= 0.5, zero_division=0), 3),
                "f1_at_threshold": round(f1_score(yt, p >= t, zero_division=0), 3)})
    return out


def _clone(pipe):
    from sklearn.base import clone
    return clone(pipe)


def calibration(r: Report, bins: int = 10) -> dict:
    """Reliability of the predicted probabilities on the test set: expected calibration error, the bins, and the
    error after isotonic calibration fitted on the training part."""
    if r.profile.task != "classification" or len(r.labels) != 2:
        raise ValueError("calibration is for two-class problems")
    yt = np.asarray(r.y_test)
    p = r.pipe.predict_proba(r.X_test)[:, 1]

    def ece(prob):
        e, rows = 0.0, []
        for lo in np.linspace(0, 1, bins, endpoint=False):
            m = (prob >= lo) & (prob < lo + 1 / bins + (1e-9 if lo + 1 / bins >= 1 else 0))
            if m.any():
                e += m.mean() * abs(prob[m].mean() - yt[m].mean())
                rows.append((round(lo + 0.5 / bins, 2), round(float(prob[m].mean()), 3),
                             round(float(yt[m].mean()), 3), int(m.sum())))
        return float(e), rows
    before, rows = ece(p)
    cal = CalibratedClassifierCV(_clone(r.pipe), method="isotonic", cv=5).fit(r.X_train, r.y_train)
    after, rows_after = ece(cal.predict_proba(r.X_test)[:, 1])
    return {"ece": round(before, 4), "ece_calibrated": round(after, 4), "bins": rows, "bins_calibrated": rows_after,
            "calibrated_model": cal}


def reliability_svg(bins: list, bins_cal: list | None = None, size: int = 320) -> str:
    pad, s = 40, size - 60

    def pts(rows):
        return " ".join(f"{pad + p * s:.1f},{pad + s - o * s:.1f}" for _, p, o, _ in rows)
    lines = [f'<line x1="{pad}" y1="{pad + s}" x2="{pad + s}" y2="{pad}" stroke="#999" stroke-dasharray="4"/>',
             f'<polyline points="{pts(bins)}" fill="none" stroke="{BLUE}" stroke-width="2"/>']
    if bins_cal:
        lines.append(f'<polyline points="{pts(bins_cal)}" fill="none" stroke="{GREEN}" stroke-width="2"/>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" font-family="sans-serif">'
            f'<rect x="{pad}" y="{pad}" width="{s}" height="{s}" fill="none" stroke="#333"/>{"".join(lines)}'
            f'<text x="{pad}" y="24" font-size="12">Predicted vs observed (blue: model, green: calibrated)</text>'
            f'<text x="{pad + s / 2}" y="{size - 8}" font-size="11" text-anchor="middle">predicted</text></svg>')


# --------------------------------------------------------------------------- fairness, explanations, errors

def fairness(r: Report, groups: pd.Series) -> list[dict]:
    """Per-group results on the test set: size, positive rate, true- and false-positive rates (classification)
    or mean absolute error (regression). The gap to the best group is shown; deciding what gap is acceptable is
    a human decision."""
    g = groups.loc[r.X_test.index].astype(str)
    yt = np.asarray(r.y_test)
    pred = r.pipe.predict(r.X_test)
    rows = []
    for name in sorted(g.unique()):
        m = (g == name).to_numpy()
        if r.profile.task == "classification" and len(r.labels) == 2:
            pos = yt[m] == 1
            rows.append({"group": name, "n": int(m.sum()), "selection_rate": round(float((pred[m] == 1).mean()), 3),
                         "tpr": round(float((pred[m][pos] == 1).mean()), 3) if pos.any() else None,
                         "fpr": round(float((pred[m][~pos] == 1).mean()), 3) if (~pos).any() else None})
        elif r.profile.task == "classification":
            rows.append({"group": name, "n": int(m.sum()), "accuracy": round(float((yt[m] == pred[m]).mean()), 3)})
        else:
            rows.append({"group": name, "n": int(m.sum()), "mae": round(float(mean_absolute_error(yt[m], pred[m])), 3)})
    key = next((k for k in ("selection_rate", "mae", "accuracy") if rows and k in rows[0]), "accuracy")
    vals = [x[key] for x in rows if x[key] is not None]
    if vals:
        lo, hi = min(vals), max(vals)
        for x in rows:
            x["ratio_to_highest" if key != "mae" else "gap_to_lowest"] = (
                round(x[key] / hi, 3) if key != "mae" and hi else round(x[key] - lo, 3))
    return rows


def explain_row(r: Report, row: pd.DataFrame, top: int = 8) -> list[tuple[str, float]]:
    """How much each feature moves this row's prediction: the change when the feature is replaced by the training
    median (numbers) or most common value (categories). An approximation in the spirit of SHAP, without the
    extra package; interactions are not split fairly between features."""
    def score(x):
        if r.profile.task == "classification":
            p = r.pipe.predict_proba(x)
            return p[:, 1] if p.shape[1] == 2 else p.max(axis=1)
        return r.pipe.predict(x)
    base = float(score(row)[0])
    out = []
    for c in r.X_train.columns:
        x = row.copy()
        col = r.X_train[c]
        x[c] = col.median() if pd.api.types.is_numeric_dtype(col) else col.mode().iloc[0]
        out.append((c, round(base - float(score(x)[0]), 4)))
    return sorted(out, key=lambda t: -abs(t[1]))[:top]


def error_slices(r: Report, bins: int = 4, top: int = 8, min_n: int = 10) -> list[dict]:
    """Where the model is worst: each feature cut into quartiles (or its categories), ranked by error."""
    X, yt = r.X_test, np.asarray(r.y_test)
    pred = r.pipe.predict(X)
    err = (pred != yt).astype(float) if r.profile.task == "classification" else np.abs(pred - yt)
    overall = float(err.mean())
    rows = []
    for c in X.columns:
        s = X[c]
        try:
            num = pd.api.types.is_numeric_dtype(s)
            keys = pd.qcut(s, bins, duplicates="drop").astype(str) if num else s.astype(str)
        except ValueError:
            continue
        for k in keys.unique():
            m = (keys == k).to_numpy()
            if m.sum() >= min_n:
                rows.append({"feature": c, "slice": k, "n": int(m.sum()), "error": round(float(err[m].mean()), 4),
                             "vs_overall": round(float(err[m].mean()) / overall, 2) if overall else 0})
    return sorted(rows, key=lambda x: -x["error"])[:top]


# --------------------------------------------------------------------------- time series

def forecast(df: pd.DataFrame, time: str, target: str, horizon: int = 12, season: int | None = None,
             folds: int = 3) -> dict:
    """Forecast a regular series with gradient boosting on the changes between steps (lags and a rolling mean),
    checked by a rolling-origin backtest
    against the seasonal-naive forecast (same value one season ago). If boosting does not beat it, the report
    says so and the naive forecast is the one to use."""
    s = df[[time, target]].dropna().copy()
    s[time] = pd.to_datetime(s[time])
    s = s.sort_values(time).set_index(time)[target].astype(float)
    freq = pd.infer_freq(s.index[:50]) or "D"
    season = season or {"D": 7, "W": 52, "M": 12, "MS": 12, "ME": 12, "H": 24, "h": 24, "Q": 4, "QS": 4}.get(
        freq.split("-")[0], 7)
    lags = sorted({1, 2, 3, season})

    def frame(series):
        f = pd.DataFrame({f"lag{k}": series.shift(k) for k in lags})
        f["roll"] = series.shift(1).rolling(season, min_periods=1).mean()
        return f

    def fit_predict(train, steps):
        # model the step-to-step change, so a trend carries on instead of flattening out
        d = train.diff()
        f = frame(d).dropna()
        m = HistGradientBoostingRegressor(random_state=0).fit(f, d.loc[f.index])
        hist, level = d.copy(), float(train.iloc[-1])
        idx = pd.date_range(train.index[-1], periods=steps + 1, freq=freq)[1:]
        out = []
        for t in idx:
            hist.loc[t] = np.nan
            step = float(m.predict(frame(hist).iloc[[-1]])[0])
            hist.loc[t] = step
            level += step
            out.append(level)
        return pd.Series(out, index=idx)

    if len(s) < season * 2 + horizon * folds:
        raise ValueError(f"need at least {season * 2 + horizon * folds} points for a backtest")
    errs_m, errs_n = [], []
    for k in range(folds, 0, -1):
        cut = len(s) - k * horizon
        train, test = s.iloc[:cut], s.iloc[cut:cut + horizon]
        pm = fit_predict(train, len(test)).to_numpy()
        pn = np.array([train.iloc[-season + (i % season)] for i in range(len(test))])
        errs_m.append(mean_absolute_error(test, pm))
        errs_n.append(mean_absolute_error(test, pn))
    model_mae, naive_mae = float(np.mean(errs_m)), float(np.mean(errs_n))
    use_model = model_mae < naive_mae
    fut = fit_predict(s, horizon) if use_model else pd.Series(
        [s.iloc[-season + (i % season)] for i in range(horizon)],
        index=pd.date_range(s.index[-1], periods=horizon + 1, freq=freq)[1:])
    return {"frequency": freq, "season": season, "backtest_mae_model": round(model_mae, 3),
            "backtest_mae_seasonal_naive": round(naive_mae, 3), "used": "boosting" if use_model else "seasonal naive",
            "forecast": [(t.date().isoformat(), round(float(v), 3)) for t, v in fut.items()], "history": s}


def forecast_svg(history: pd.Series, fc: list, w: int = 640, h: int = 260) -> str:
    hist = history.iloc[-max(len(fc) * 4, 24):]
    vals = list(hist.to_numpy()) + [v for _, v in fc]
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or 1
    n = len(vals)

    def xy(i, v):
        return f"{40 + i * (w - 60) / max(n - 1, 1):.1f},{h - 30 - (v - lo) / span * (h - 60):.1f}"
    a = " ".join(xy(i, v) for i, v in enumerate(hist.to_numpy()))
    b = " ".join(xy(len(hist) - 1 + i, v) for i, v in enumerate([hist.iloc[-1]] + [v for _, v in fc]))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" font-family="sans-serif">'
            f'<text x="10" y="18" font-size="13">History (blue) and forecast (yellow)</text>'
            f'<polyline points="{a}" fill="none" stroke="{BLUE}" stroke-width="2"/>'
            f'<polyline points="{b}" fill="none" stroke="{YELLOW}" stroke-width="2.5" stroke-dasharray="6 3"/></svg>')


# --------------------------------------------------------------------------- outputs

def model_card(r: Report, target: str, data_name: str, extras: dict | None = None) -> str:
    e = extras or {}
    lines = [f"# Model card: {target}", "", "## Model", "", f"- Model: {r.best}, inside one pipeline "
             "(imputation, scaling, one-hot encoding)", f"- Task: {r.profile.task}; data: {data_name} "
             f"({r.profile.rows} rows)", f"- Split: {r.split}; train {r.n_train}, test {r.n_test}", "",
             "## Results on the held-out test set", ""]
    for k, v in r.test.items():
        lo, hi = r.test_ci.get(k, (math.nan, math.nan))
        lines.append(f"- {k}: {v:.3f} (95% bootstrap interval {lo:.3f}–{hi:.3f})")
    lines += ["", "## Most important features", ""] + [f"- {f}: {v:.4f}" for f, v in r.importance[:8]]
    if r.profile.dropped:
        lines += ["", "## Left out before modelling", ""] + [f"- {c}: {why}" for c, why in r.profile.dropped.items()]
    if e.get("calibration"):
        lines += ["", f"## Calibration\n\nExpected calibration error {e['calibration']['ece']} "
                  f"({e['calibration']['ece_calibrated']} after isotonic calibration)."]
    if e.get("fairness"):
        lines += ["", "## Results by group", "", "| " + " | ".join(e["fairness"][0]) + " |",
                  "|" + "---|" * len(e["fairness"][0])]
        lines += ["| " + " | ".join(str(v) for v in x.values()) + " |" for x in e["fairness"]]
    lines += ["", "## Intended use and limits", "", "- A baseline to compare against, not a deployed decision "
              "system. Check it on new data (`usta drift`) before relying on it.",
              "- Results hold for data like the training data; groups with few rows have wide uncertainty.", ""]
    return "\n".join(lines)


def roman_urdu(r: Report, target: str) -> str:
    k, v = next(iter(r.test.items()))
    top = ", ".join(f for f, _ in r.importance[:3])
    left = ", ".join(r.profile.dropped) or "koi nahi"
    return (f"**Khulasa:** {target} ke liye sab se acha model '{r.best}' raha. Test data par {k} = {v:.3f} "
            f"(yani model ne pehle na dekhe gaye {r.n_test} records par ye natija diya). Sab se ahem columns: {top}. "
            f"Jo columns leak ya ID ki wajah se nikale gaye: {left}. Ye ek buniyadi (baseline) natija hai; asal "
            "faisle se pehle naye data par check zaroor karein.")


def notebook(data: str, target: str, group: str | None, time: str | None, seed: int) -> dict:
    """A Jupyter notebook that reruns the same analysis, for Kaggle or a colleague."""
    def code(src):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}

    def md(src):
        return {"cell_type": "markdown", "metadata": {}, "source": src}
    cells = [md(f"# Baseline for `{target}`\n\nLeakage checks, a held-out test set and four models compared by "
                "cross-validation (USTA)."),
             code("!pip install -q git+https://github.com/MHKhan50/usta-automl-agent  # skip if installed"),
             code(f"import pandas as pd\nfrom usta.core import run\nfrom usta.report import markdown\n"
                  f"df = pd.read_csv({data!r})\nr = run(df, {target!r}, group={group!r}, time={time!r}, seed={seed})"),
             code("from IPython.display import Markdown\nMarkdown(markdown(r, " + repr(target) + "))"),
             code("pd.DataFrame(r.importance, columns=['feature', 'importance']).head(15)")]
    return {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                        "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def kaggle_files(folder: Path, slug: str, title: str, dataset: str | None, gpu: bool = False) -> str:
    """kernel-metadata.json next to the notebook; returns the command that pushes it (run it yourself)."""
    meta = {"id": slug, "title": title, "code_file": "notebook.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": gpu, "enable_internet": True,
            "dataset_sources": [dataset] if dataset else [], "competition_sources": [], "kernel_sources": []}
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    return f"kaggle kernels push -p {folder}"


def save_model(r: Report, path: Path, target: str) -> None:
    import joblib
    joblib.dump({"pipe": r.pipe, "labels": r.labels, "features": list(r.X_train.columns), "target": target,
                 "task": r.profile.task}, path)


def predict(model_path: Path, df: pd.DataFrame) -> pd.DataFrame:
    import joblib
    m = joblib.load(model_path)
    missing = [c for c in m["features"] if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")
    X = df[m["features"]]
    out = df.copy()
    pred = m["pipe"].predict(X)
    out[f"predicted_{m['target']}"] = [m["labels"][int(p)] for p in pred] if m["labels"] else pred
    if m["task"] == "classification" and len(m["labels"]) == 2:
        out["probability"] = m["pipe"].predict_proba(X)[:, 1].round(4)
    return out


def serve(model_path: Path, port: int = 8791) -> None:  # pragma: no cover - a blocking server
    """POST /predict with a JSON list of records; answers with the predictions. Listens on this computer only."""
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/predict":
                self.send_error(404)
                return
            n = int(self.headers.get("Content-Length", 0))
            if n > 20_000_000:
                self.send_error(413)
                return
            try:
                rows = json.loads(self.rfile.read(n) or b"[]")
                res = predict(model_path, pd.DataFrame(rows if isinstance(rows, list) else [rows]))
                body = res.to_json(orient="records").encode()
                self.send_response(200)
            except (ValueError, KeyError) as e:
                body = json.dumps({"error": str(e)}).encode()
                self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    print(f"POST JSON records to http://127.0.0.1:{port}/predict (Ctrl+C to stop)")
    HTTPServer(("127.0.0.1", port), H).serve_forever()


__all__ = ["task_of"]

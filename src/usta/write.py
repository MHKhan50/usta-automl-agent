"""Writing up a run: a Methods and Results draft for a paper or report, and a plain-language explanation.

* `methods_results` fills a Methods and Results draft from the run itself (rows, task, split, preprocessing, models,
  cross-validation, test scores with bootstrap intervals, permutation importance), so every number in it is the
  number the run produced. It is a draft for the author to check and rewrite, and it says what was not done.
* `plain` explains the result for someone who is not a data scientist. A local model (Ollama) may reword it, but
  its text is kept only if every number in it appears in the facts it was given; otherwise the fixed wording is used.
"""

from __future__ import annotations

import json
import re
import urllib.request

from .core import Report

METRIC_NAMES = {"roc_auc": "ROC AUC", "balanced_accuracy": "balanced accuracy", "f1": "F1", "f1_macro": "macro F1",
                "accuracy": "accuracy", "macro_f1": "macro F1", "brier": "Brier score",
                "r2": "R²", "mae": "mean absolute error", "rmse": "root mean squared error"}


def _m(k: str) -> str:
    return METRIC_NAMES.get(k, k.replace("_", " "))


def _model_list(r: Report) -> str:
    names = list(r.cv)
    return ", ".join(names[:-1]) + f" and {names[-1]}" if len(names) > 1 else names[0]


def methods_results(r: Report, target: str, data_name: str = "the dataset", folds: int = 5, boots: int = 1000) -> str:
    p = r.profile
    feats = [c for c in p.columns if c != target and c not in p.dropped]
    n_cat = sum(1 for c in feats if not p.columns[c].get("numeric", True))
    dropped = "; ".join(f"`{c}` ({why})" for c, why in p.dropped.items())
    baseline = next((k for k in r.cv if k.startswith("dummy")), None)
    name = data_name[:1].upper() + data_name[1:]
    lines = ["## Methods", "",
             f"**Data.** {name} has {p.rows:,} rows with a non-missing `{target}`; the task was treated as "
             f"{p.task}. {len(feats)} columns were used as features"
             + (f" ({n_cat} categorical)" if n_cat else "") + "."
             + (f" Columns left out before modelling: {dropped}." if dropped else ""), "",
             f"**Split.** Split: {r.split}, giving {r.n_train:,} training and {r.n_test:,} test rows. "
             "The test rows were used once, after model selection.", "",
             "**Preprocessing.** Fitted on the training data only, inside each cross-validation fold: numeric "
             "columns imputed with the median and standardised; categorical columns imputed with the most frequent "
             "value and one-hot encoded, with categories seen fewer than five times grouped.", "",
             f"**Models.** {_model_list(r)}" + (f", with {baseline} as the floor any useful model must beat" if
                                                  baseline else "") + ". "
             f"Models were compared by {folds}-fold cross-validation on the training rows using {_m(r.scoring)}, "
             "with default settings (no tuning).", "",
             f"**Evaluation.** The selected model was refitted on all training rows and scored on the test rows. "
             f"95% confidence intervals come from {boots:,} bootstrap resamples of the test rows. Feature "
             "importance is permutation importance on the test rows (10 repeats).", "",
             "## Results", "",
             f"| Model | Cross-validated {_m(r.scoring)} (mean ± SD) |", "|---|---|"]
    for name, (mean, sd) in sorted(r.cv.items(), key=lambda kv: -kv[1][0]):
        lines.append(f"| {name}{' (selected)' if name == r.best else ''} | {mean:.3f} ± {sd:.3f} |")
    lines += ["", f"On the test rows, the {r.best} reached "
              + "; ".join(f"{_m(k)} {v:.3f} (95% CI {r.test_ci[k][0]:.3f}–{r.test_ci[k][1]:.3f})"
                          if k in r.test_ci else f"{_m(k)} {v:.3f}" for k, v in r.test.items()) + "."]
    if baseline:
        b = r.cv[baseline][0]
        best = r.cv[r.best][0]
        lines.append(f"Its cross-validated {_m(r.scoring)} of {best:.3f} compares with {b:.3f} for the {baseline}.")
    if r.importance:
        top = ", ".join(f"`{f}` ({v:.3f})" for f, v in r.importance[:5])
        lines.append(f"The features whose shuffling hurt the test score most were {top}.")
    lines += ["", "## Limitations (to keep or edit)", "",
              "- One split and default hyperparameters; a nested search could change the ranking of close models.",
              "- Permutation importance shows what this model relies on, not what causes the outcome, and "
              "correlated features share their importance.",
              "- The test rows come from the same source as the training rows; performance on data from another "
              "site or period is untested" + (" beyond the time-based split." if "time" in r.split else "."),
              ""]
    return "\n".join(lines)


# ------------------------------------------------------------------------------------- plain language
def facts(r: Report, target: str) -> dict:
    main = next(iter(r.test))
    return {"target": target, "task": r.profile.task, "rows": r.profile.rows, "test_rows": r.n_test,
            "best_model": r.best, "main_measure": _m(main), "score": round(r.test[main], 3),
            "ci": [round(x, 3) for x in r.test_ci.get(main, (r.test[main], r.test[main]))],
            "baseline": {k: round(v[0], 3) for k, v in r.cv.items() if k.startswith("dummy")},
            "top_features": [f for f, _ in r.importance[:3]], "left_out": list(r.profile.dropped)}


def plain_fixed(f: dict) -> str:
    what = "which group a row belongs to" if f["task"] == "classification" else "a number"
    base = next(iter(f["baseline"].values()), None)
    s = [f"We tried to predict {f['target']} ({what}) from the other columns, using {f['rows']:,} rows.",
         f"The best method was {f['best_model']}. On {f['test_rows']:,} rows it had never seen, its "
         f"{f['main_measure']} was {f['score']} (likely between {f['ci'][0]} and {f['ci'][1]})."]
    if base is not None:
        s.append(f"For comparison, a guess that ignores the data scores {base} on the same measure.")
    if f["top_features"]:
        s.append(f"It leaned most on {', '.join(f['top_features'])}; that shows what the method uses, not what "
                 f"causes {f['target']}.")
    if f["left_out"]:
        s.append(f"These columns were left out because they would have given the answer away or could not be used: "
                 f"{', '.join(f['left_out'])}.")
    s.append("Check it on newer data before relying on it.")
    return " ".join(s)


def _numbers(text: str) -> set[str]:
    return {n.rstrip(".").replace(",", "") for n in re.findall(r"\d[\d,]*\.?\d*", text)}


def grounded(text: str, f: dict) -> bool:
    """Every number in the text must appear in the facts (so the model cannot invent a score)."""
    allowed = _numbers(json.dumps(f)) | _numbers(plain_fixed(f))
    return _numbers(text) <= allowed


def plain(r: Report, target: str, model: str | None = None, url: str = "http://127.0.0.1:11434",
          opener=None) -> tuple[str, str]:
    """(text, source): source is 'local model' when the reworded text passed the number check, else 'fixed'."""
    f = facts(r, target)
    fixed = plain_fixed(f)
    if not model:
        return fixed, "fixed"
    prompt = ("Rewrite this explanation of a prediction model for a manager with no statistics background, in at "
              "most 120 words. Use only these facts and numbers; add no new numbers or claims.\n\nFacts: "
              + json.dumps(f) + "\n\nExplanation: " + fixed)
    body = json.dumps({"model": model, "prompt": prompt, "stream": False, "options": {"temperature": 0}}).encode()
    try:
        req = urllib.request.Request(f"{url}/api/generate", data=body, headers={"Content-Type": "application/json"})
        with (opener or urllib.request.urlopen)(req, timeout=120) as resp:
            text = json.loads(resp.read().decode()).get("response", "").strip()
    except OSError:
        return fixed, "fixed"
    if text and grounded(text, f):
        return text, "local model"
    return fixed, "fixed"

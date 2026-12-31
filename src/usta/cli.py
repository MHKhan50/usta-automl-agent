"""usta DATA.csv --target COLUMN [--group COLUMN] [--time COLUMN] [--out out]
usta full DATA --target COLUMN [--fair COLUMN] [--tune] [--urdu]   report + checks + model card + saved model
usta clean | drift | forecast | predict | serve | notebook ...       (usta COMMAND -h for each)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .core import run
from .report import figures, markdown


def main(argv=None) -> int:
    import sys
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in SUB:
        return _more(args)
    p = argparse.ArgumentParser(prog="usta", description="Careful baseline report from one CSV")
    p.add_argument("data", type=Path)
    p.add_argument("--target", required=True)
    p.add_argument("--group", help="e.g. patient_id: keeps each group on one side of the split")
    p.add_argument("--time", help="date column: the latest rows become the test set")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--out", type=Path, default=Path("out"))
    a = p.parse_args(args)
    from .more import load
    df = load(a.data)
    if a.target not in df.columns:
        raise SystemExit(f"no column {a.target!r} in {a.data}")
    r = run(df, a.target, a.group, a.time, seed=a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "report.md").write_text(markdown(r, a.target), encoding="utf-8")
    figures(r, a.out)
    print(
        f"best {r.best}; test {', '.join(f'{k} {v:.3f}' for k, v in r.test.items())}; "
        f"left out: {', '.join(r.profile.dropped) or 'none'}; written to {a.out}/report.md"
    )
    return 0


SUB = {"full", "clean", "drift", "forecast", "predict", "serve", "notebook", "write"}


def _common(p) -> None:
    p.add_argument("data", type=Path, help="CSV, Excel, Parquet or JSON")
    p.add_argument("--target", required=True)
    p.add_argument("--group")
    p.add_argument("--time")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--out", type=Path, default=Path("out"))


def _more(args: list[str]) -> int:
    import json

    from . import more
    p = argparse.ArgumentParser(prog="usta")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("full", help="baseline report plus imbalance, calibration, fairness, error slices, "
                       "explanations, model card, saved model and notebook")
    _common(f)
    f.add_argument("--fair", help="column to compare results across (e.g. sex, site)")
    f.add_argument("--tune", action="store_true", help="random search for gradient boosting (slower)")
    f.add_argument("--urdu", action="store_true", help="add a Roman Urdu summary")
    c = sub.add_parser("clean", help="problems to look at before modelling, and a cleaned copy")
    c.add_argument("data", type=Path)
    c.add_argument("--out", type=Path, default=Path("out"))
    d = sub.add_parser("drift", help="what changed between the training data and new data (PSI per column)")
    d.add_argument("old", type=Path)
    d.add_argument("new", type=Path)
    fc = sub.add_parser("forecast", help="forecast a series with a backtest against the seasonal-naive forecast")
    fc.add_argument("data", type=Path)
    fc.add_argument("--time", required=True)
    fc.add_argument("--target", required=True)
    fc.add_argument("--horizon", type=int, default=12)
    fc.add_argument("--season", type=int, help="points per season (default from the frequency)")
    fc.add_argument("--out", type=Path, default=Path("out"))
    pr = sub.add_parser("predict", help="score a new file with a saved model")
    pr.add_argument("model", type=Path)
    pr.add_argument("data", type=Path)
    pr.add_argument("--out", type=Path, default=Path("out/predictions.csv"))
    sv = sub.add_parser("serve", help="a small prediction server on this computer (POST /predict)")
    sv.add_argument("model", type=Path)
    sv.add_argument("--port", type=int, default=8791)
    wr = sub.add_parser("write", help="a Methods and Results draft and a plain-language explanation of a run")
    _common(wr)
    wr.add_argument("--name", default="the dataset", help="how the draft names the data")
    wr.add_argument("--model", help="a local Ollama model to reword the plain explanation, e.g. qwen2.5:7b")
    nb = sub.add_parser("notebook", help="a notebook that reruns the analysis, with Kaggle push files")
    nb.add_argument("data")
    nb.add_argument("--target", required=True)
    nb.add_argument("--group")
    nb.add_argument("--time")
    nb.add_argument("--seed", type=int, default=17)
    nb.add_argument("--kaggle", help="kernel slug, e.g. mhkhan50/usta-baseline")
    nb.add_argument("--dataset", help="Kaggle dataset slug the notebook reads")
    nb.add_argument("--out", type=Path, default=Path("out/notebook"))
    a = p.parse_args(args)
    if a.cmd == "write":
        from . import core, write

        df = more.load(a.data)
        r = core.run(df, a.target, a.group, a.time, seed=a.seed)
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "methods_results.md").write_text(write.methods_results(r, a.target, a.name), encoding="utf-8")
        text, src = write.plain(r, a.target, a.model)
        (a.out / "plain_explanation.md").write_text(text + "\n", encoding="utf-8")
        print(text)
        print(f"({src} wording) written: {a.out}/methods_results.md and plain_explanation.md")
        return 0

    if a.cmd == "clean":
        notes, cleaned = more.cleaning(more.load(a.data))
        a.out.mkdir(parents=True, exist_ok=True)
        cleaned.to_csv(a.out / "cleaned.csv", index=False)
        (a.out / "cleaning.md").write_text("# Cleaning report\n\n" + "\n".join(f"- {n}" for n in notes) + "\n",
                                          encoding="utf-8")
        print("\n".join(f"- {n}" for n in notes) or "nothing to fix")
        print(f"cleaned copy: {a.out}/cleaned.csv")
        return 0
    if a.cmd == "drift":
        rows = more.drift(more.load(a.old), more.load(a.new))
        for r in rows:
            print(f"{r['column']:30} {r['psi'] if r['psi'] is not None else '':>7}  {r['level']}")
        return 1 if any(r["level"] == "shift" for r in rows) else 0
    if a.cmd == "forecast":
        res = more.forecast(more.load(a.data), a.time, a.target, a.horizon, a.season)
        a.out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(res["forecast"], columns=[a.time, f"forecast_{a.target}"]).to_csv(a.out / "forecast.csv",
                                                                                     index=False)
        (a.out / "forecast.svg").write_text(more.forecast_svg(res["history"], res["forecast"]), encoding="utf-8")
        print(f"backtest MAE: boosting {res['backtest_mae_model']}, seasonal naive "
              f"{res['backtest_mae_seasonal_naive']}; using {res['used']}; written to {a.out}/forecast.csv")
        return 0
    if a.cmd == "predict":
        out = more.predict(a.model, more.load(a.data))
        a.out.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(a.out, index=False)
        print(f"{len(out)} rows scored; written to {a.out}")
        return 0
    if a.cmd == "serve":
        more.serve(a.model, a.port)
        return 0
    if a.cmd == "notebook":
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "notebook.ipynb").write_text(json.dumps(more.notebook(a.data, a.target, a.group, a.time, a.seed),
                                                         indent=1))
        print(f"written to {a.out}/notebook.ipynb")
        if a.kaggle:
            print("then run:", more.kaggle_files(a.out, a.kaggle, f"Baseline for {a.target}", a.dataset))
        return 0

    df = more.load(a.data)
    if a.target not in df.columns:
        raise SystemExit(f"no column {a.target!r} in {a.data}")
    r = run(df, a.target, a.group, a.time, seed=a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    text = markdown(r, a.target)
    figures(r, a.out)
    extras = {}
    binary = r.profile.task == "classification" and len(r.labels) == 2
    if r.profile.task == "classification":
        im = more.imbalance(r)
        text += f"\n## Classes\n\nShares {im['shares']} (largest/smallest {im['ratio']})."
        if "threshold" in im:
            text += (f" Best F1 threshold from training folds {im['threshold']}: test F1 {im['f1_at_threshold']} "
                     f"(at 0.5: {im['f1_at_0.5']}).")
        text += "\n"
    if binary:
        cal = more.calibration(r)
        extras["calibration"] = cal
        (a.out / "calibration.svg").write_text(more.reliability_svg(cal["bins"], cal["bins_calibrated"]),
                                               encoding="utf-8")
        text += (f"\n## Calibration\n\nExpected calibration error {cal['ece']}; after isotonic calibration "
                 f"{cal['ece_calibrated']} (calibration.svg).\n")
    if a.fair:
        extras["fairness"] = more.fairness(r, df.loc[df[a.target].notna()].reset_index(drop=True)[a.fair])
    sl = more.error_slices(r)
    if sl:
        text += ("\n## Where the model is worst\n\n| Feature | Slice | Rows | Error | × overall |\n"
                 "|---|---|---|---|---|\n")
        text += "\n".join(f"| {x['feature']} | {x['slice']} | {x['n']} | {x['error']} | {x['vs_overall']} |"
                           for x in sl) + "\n"
    ex = more.explain_row(r, r.X_test.iloc[[0]])
    text += ("\n## Example explanation (first test row)\n\n" + "\n".join(f"- {f}: {v:+.4f}" for f, v in ex)
             + "\n\n(change in the prediction when the feature is set to a typical value; an approximation)\n")
    if a.tune:
        t = more.tune(r, seed=a.seed)
        text += (f"\n## Tuning\n\nRandom search CV {t['scoring']} {t['cv']} vs untuned best {t['untuned_cv']}; "
                 f"test {t['test']}. " + ("Tuning helped." if t["helped"] else "Tuning did not clearly help: "
                                          "keep the simpler model.") + f" Settings: {t['best_params']}\n")
    if a.urdu:
        text += "\n## Khulasa (Roman Urdu)\n\n" + more.roman_urdu(r, a.target) + "\n"
    (a.out / "report.md").write_text(text, encoding="utf-8")
    (a.out / "model_card.md").write_text(more.model_card(r, a.target, a.data.name, extras), encoding="utf-8")
    more.save_model(r, a.out / "model.joblib", a.target)
    (a.out / "notebook.ipynb").write_text(json.dumps(more.notebook(str(a.data), a.target, a.group, a.time,
                                                                   a.seed), indent=1))
    print(f"best {r.best}; written to {a.out}: report.md, model_card.md, model.joblib, notebook.ipynb"
          + (", calibration.svg" if binary else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

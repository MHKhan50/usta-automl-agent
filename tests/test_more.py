import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from usta import more
from usta.cli import main
from usta.core import run

EX = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture(scope="module")
def cancer():
    df = pd.read_csv(EX / "breast_cancer.csv")
    return df, run(df, "benign", boots=50)


def test_load_formats(tmp_path):
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    df.to_excel(tmp_path / "d.xlsx", index=False)
    df.to_json(tmp_path / "d.jsonl", orient="records", lines=True)
    assert more.load(tmp_path / "d.xlsx").equals(df) and more.load(tmp_path / "d.jsonl")["b"].tolist() == ["x", "y"]


def test_cleaning_reports_every_change():
    df = pd.DataFrame({"id": range(50), "age": ["30", "41", "-3", "1,200", "n/a"] * 10,
                       "sex": [" Male", "male", "F", "F", "?"] * 10})
    df = pd.concat([df, df.head(2)], ignore_index=True)
    notes, out = more.cleaning(df)
    text = " ".join(notes)
    assert "duplicate" in text and "trimmed" in text and "placeholder" in text and "numbers stored as text" in text
    assert "different capitals" in text and out["age"].dtype.kind == "f" and out["age"].isna().any()
    assert "negative" in text


def test_drift():
    rng = np.random.default_rng(0)
    old = pd.DataFrame({"x": rng.normal(0, 1, 2000), "c": rng.choice(["a", "b"], 2000)})
    new = pd.DataFrame({"x": rng.normal(1.5, 1, 2000), "c": rng.choice(["a", "b"], 2000), "z": 1})
    rows = {r["column"]: r for r in more.drift(old, new)}
    assert rows["x"]["level"] == "shift" and rows["c"]["level"] == "stable" and rows["z"]["level"] == "new column"


def test_imbalance_calibration_fairness_explain_errors(cancer):
    df, r = cancer
    im = more.imbalance(r)
    assert set(im["shares"]) and 0.05 <= im["threshold"] <= 0.95
    cal = more.calibration(r)
    assert 0 <= cal["ece"] < 0.2 and more.reliability_svg(cal["bins"]).startswith("<svg")
    groups = pd.Series(np.where(np.arange(len(df)) % 2, "A", "B"))
    fr = more.fairness(r, groups)
    assert {x["group"] for x in fr} == {"A", "B"} and max(x["ratio_to_highest"] for x in fr) == 1.0
    ex = more.explain_row(r, r.X_test.iloc[[0]], top=5)
    assert len(ex) == 5 and abs(ex[0][1]) >= abs(ex[-1][1])
    sl = more.error_slices(r, top=3)
    assert all(s["n"] >= 10 for s in sl)


def test_regression_fairness_and_tuning():
    d = pd.read_csv(EX / "diabetes.csv")
    r = run(d, "target", group="patient_id", boots=20)
    fr = more.fairness(r, d["sex"])
    assert "mae" in fr[0] and "accuracy" not in fr[0] and min(x["gap_to_lowest"] for x in fr) == 0
    t = more.tune(r, iters=3)
    assert {"cv", "test", "helped", "best_params"} <= set(t)


def test_forecast_beats_naive_on_trend():
    rng = np.random.default_rng(0)
    n = 180
    ts = pd.DataFrame({"week": pd.date_range("2022-01-02", periods=n, freq="W"),
                       "sales": 100 + 10 * np.sin(np.arange(n) * 2 * np.pi / 52) + np.arange(n) * 0.3
                       + rng.normal(0, 1, n)})
    f = more.forecast(ts, "week", "sales", horizon=8)
    assert f["used"] == "boosting" and f["backtest_mae_model"] < f["backtest_mae_seasonal_naive"]
    assert len(f["forecast"]) == 8 and f["forecast"][0][1] > 140
    with pytest.raises(ValueError):
        more.forecast(ts.head(40), "week", "sales")


def test_outputs(tmp_path, cancer):
    df, r = cancer
    card = more.model_card(r, "benign", "breast_cancer.csv")
    assert "Model card" in card and "Intended use" in card
    assert "Khulasa" in more.roman_urdu(r, "benign")
    nb = more.notebook("data.csv", "benign", None, None, 17)
    assert nb["nbformat"] == 4 and any("run(df" in "".join(c["source"]) for c in nb["cells"])
    cmd = more.kaggle_files(tmp_path, "me/usta", "t", "me/data")
    assert cmd.startswith("kaggle kernels push") and json.loads((tmp_path / "kernel-metadata.json").read_text())[
        "is_private"]
    more.save_model(r, tmp_path / "m.joblib", "benign")
    p = more.predict(tmp_path / "m.joblib", df.head(5))
    assert "predicted_benign" in p and "probability" in p
    with pytest.raises(ValueError):
        more.predict(tmp_path / "m.joblib", df[["record_id"]])


def test_cli(tmp_path):
    out = tmp_path / "o"
    assert main(["full", str(EX / "breast_cancer.csv"), "--target", "benign", "--urdu", "--out", str(out)]) == 0
    for f in ("report.md", "model_card.md", "model.joblib", "notebook.ipynb", "calibration.svg"):
        assert (out / f).exists(), f
    assert main(["clean", str(EX / "diabetes.csv"), "--out", str(tmp_path / "c")]) == 0
    assert main(["notebook", "d.csv", "--target", "y", "--kaggle", "me/x", "--out", str(tmp_path / "n")]) == 0
    assert main([str(EX / "diabetes.csv"), "--target", "target", "--group", "patient_id", "--out",
                 str(tmp_path / "b")]) == 0

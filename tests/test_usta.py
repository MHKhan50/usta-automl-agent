import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from usta.cli import main
from usta.core import leakage, run, task_of

EX = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture(scope="session", autouse=True)
def data():
    if not (EX / "breast_cancer.csv").exists():
        subprocess.run([sys.executable, str(EX / "make_examples.py")], check=True)


def test_task_detection():
    assert task_of(pd.Series([0, 1] * 50)) == "classification"
    assert task_of(pd.Series(["a", "b"] * 50)) == "classification"
    assert task_of(pd.Series(np.linspace(0, 1, 500))) == "regression"


def test_planted_problems_are_found():
    df = pd.read_csv(EX / "breast_cancer.csv")
    drop = leakage(df, "benign", "classification", None, None)
    assert set(drop) == {"record_id", "site", "review_outcome"}
    assert "ID-like" in drop["record_id"] and drop["site"] == "constant" and "leakage" in drop["review_outcome"]


def test_numeric_leak_by_auc():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    df = pd.DataFrame({"y": y, "leak": y * 10 + rng.normal(0, 0.1, 400), "noise": rng.normal(size=400)})
    assert "leak" in leakage(df, "y", "classification", None, None)


def test_group_split_keeps_groups_apart():
    df = pd.read_csv(EX / "diabetes.csv")
    r = run(df, "target", group="patient_id", boots=100)
    assert "by group" in r.split and r.profile.task == "regression" and "patient_id" not in r.profile.dropped
    assert r.n_train + r.n_test == len(df)


def test_time_split_uses_latest_rows_as_test():
    rng = np.random.default_rng(1)
    n = 300
    df = pd.DataFrame({"day": pd.date_range("2026-01-01", periods=n).astype(str), "x": rng.normal(size=n)})
    df["y"] = (df["x"] + rng.normal(0, 0.5, n) > 0).astype(int)
    r = run(df, "y", time="day", boots=100)
    assert r.split.startswith("by time") and r.n_test == 60


def test_full_run_beats_dummy_and_is_seeded():
    df = pd.read_csv(EX / "breast_cancer.csv")
    a = run(df, "benign", boots=200)
    b = run(df, "benign", boots=200)
    assert a.test == b.test
    assert a.cv[a.best][0] > a.cv["dummy (majority class)"][0] + 0.3
    assert a.test_ci["roc_auc"][0] <= a.test["roc_auc"] <= a.test_ci["roc_auc"][1]


def test_cli(tmp_path):
    assert main([str(EX / "breast_cancer.csv"), "--target", "benign", "--out", str(tmp_path)]) == 0
    text = (tmp_path / "report.md").read_text()
    assert "review_outcome" in text and (tmp_path / "usta_report.png").exists()
    with pytest.raises(SystemExit):
        main([str(EX / "breast_cancer.csv"), "--target", "nope", "--out", str(tmp_path)])

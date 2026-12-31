import json
from pathlib import Path

import pytest

from usta import write
from usta.cli import main
from usta.core import run
from usta.more import load

DATA = Path(__file__).resolve().parents[1] / "examples" / "breast_cancer.csv"


@pytest.fixture(scope="module")
def report():
    df = load(DATA)
    target = "diagnosis" if "diagnosis" in df.columns else df.columns[-1]
    return run(df, target, seed=17, boots=200), target


def test_methods_results_uses_the_runs_numbers(report):
    r, target = report
    text = write.methods_results(r, target, "the breast cancer data")
    assert "## Methods" in text and "## Results" in text and "(selected)" in text
    assert f"{r.n_test:,} test rows" in text
    main = next(iter(r.test))
    assert f"{r.test[main]:.3f}" in text and f"{r.cv[r.best][0]:.3f}" in text


def test_plain_fixed_and_local_model_check(report):
    r, target = report
    fixed, src = write.plain(r, target)
    assert src == "fixed" and str(write.facts(r, target)["score"]) in fixed

    class Resp:
        def __init__(self, text):
            self.text = text

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"response": self.text}).encode()

    f = write.facts(r, target)
    good = f"The model gets {f['main_measure']} {f['score']} on new rows."
    text, src = write.plain(r, target, "m", opener=lambda req, timeout: Resp(good))
    assert src == "local model" and text == good
    text, src = write.plain(r, target, "m", opener=lambda req, timeout: Resp("It is 99.7% accurate."))
    assert src == "fixed" and "99.7" not in text                  # an invented number is refused

    def down(req, timeout):
        raise OSError("no ollama")

    assert write.plain(r, target, "m", opener=down)[1] == "fixed"


def test_write_cli(tmp_path):
    df = load(DATA)
    target = "diagnosis" if "diagnosis" in df.columns else df.columns[-1]
    assert main(["write", str(DATA), "--target", target, "--out", str(tmp_path)]) == 0
    assert (tmp_path / "methods_results.md").exists() and (tmp_path / "plain_explanation.md").exists()

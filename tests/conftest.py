import subprocess
import sys
from pathlib import Path

import pytest

EX = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture(scope="session", autouse=True)
def example_data():
    """The example CSVs are generated, not stored in git: make them once for every test file."""
    if not (EX / "breast_cancer.csv").exists() or not (EX / "diabetes.csv").exists():
        subprocess.run([sys.executable, str(EX / "make_examples.py")], check=True)

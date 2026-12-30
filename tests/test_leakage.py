import numpy as np
import pandas as pd
from sklearn import datasets

from usta.core import leakage


def frame():
    return datasets.load_wine(as_frame=True).frame


def test_monotone_transform_of_target_is_caught():
    df = frame().assign(score=lambda d: np.exp(d.target) + 0.0)
    assert "score" in leakage(df, "target", "classification", None, None)


def test_category_naming_the_outcome_is_caught_for_many_classes():
    df = datasets.load_digits(as_frame=True).frame.iloc[:, -17:]
    df["outcome"] = "class_" + df.target.astype(str)
    assert "outcome" in leakage(df, "target", "classification", None, None)


def test_regression_leak_survives_a_nonlinear_transform():
    df = datasets.load_diabetes(as_frame=True).frame.assign(log_y=lambda d: np.log(d.target))
    assert "log_y" in leakage(df, "target", "regression", None, None)


def test_strong_but_honest_features_are_kept():
    X, y = datasets.make_classification(n_samples=600, n_features=8, n_informative=5, class_sep=2.5, random_state=3)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(8)]).assign(target=y)
    assert leakage(df, "target", "classification", None, None) == {}
    assert leakage(datasets.load_iris(as_frame=True).frame, "target", "classification", None, None) == {}

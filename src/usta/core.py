"""USTA: from one CSV and a target column to a checked baseline report.

1. Profile: types, missing values, constant and ID-like columns.
2. Leakage checks before any model: a feature that alone predicts the target almost perfectly, a near-copy of the
   target, or an ID column, is reported and left out (with the reason) instead of producing a too-good score.
3. Split: a held-out test set chosen before modelling (stratified for classes; by group if a group column is given,
   so one patient or customer never sits on both sides; by time if a time column is given).
4. Baselines with cross-validation on the training part only: a dummy model, a linear model, a random forest and
   gradient boosting, each inside one pipeline (imputation, scaling, one-hot encoding), so nothing is fitted on test.
5. The best model by CV is scored once on the test set, with a 95% bootstrap interval, plus permutation importance.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

LEAK_SCORE = 0.98  # one column alone this predictive is treated as a leak


@dataclass
class Profile:
    rows: int
    columns: dict[str, dict]
    task: str  # classification | regression
    dropped: dict[str, str] = field(default_factory=dict)


def task_of(y: pd.Series) -> str:
    if not pd.api.types.is_numeric_dtype(y) or y.nunique() <= min(20, max(2, len(y) // 50)):
        return "classification"
    return "regression"


def profile(df: pd.DataFrame, target: str) -> Profile:
    cols = {}
    for c in df.columns:
        s = df[c]
        cols[c] = {
            "dtype": str(s.dtype),
            "missing": float(s.isna().mean()),
            "unique": int(s.nunique()),
            "numeric": bool(pd.api.types.is_numeric_dtype(s)),
        }
    return Profile(len(df), cols, task_of(df[target].dropna()))


def leakage(
    df: pd.DataFrame, target: str, task: str, group: str | None, time: str | None, seed: int = 0
) -> dict[str, str]:
    """Columns to leave out, with the reason."""
    out = {}
    y = df[target]
    n = len(df)
    for c in df.columns:
        if c in (target, group, time):
            continue
        s = df[c]
        if s.nunique(dropna=False) <= 1:
            out[c] = "constant"
            continue
        if s.nunique() >= 0.95 * n and not pd.api.types.is_float_dtype(s):
            from .embed import is_image, is_text
            if not (is_text(s) or is_image(s)):    # free text and image paths are unique by nature
                out[c] = "ID-like (almost every value unique)"
            continue
        if s.astype(str).equals(y.astype(str)):
            out[c] = "copy of the target"
            continue
        mask = y.notna()
        try:
            reason = _single_column_leak(s[mask], y[mask], task, seed)
        except ValueError:
            reason = None
        if reason:
            out[c] = reason
    return out


def _single_column_leak(s: pd.Series, y: pd.Series, task: str, seed: int) -> str | None:
    """Does this one column, on its own, predict the target almost perfectly?

    Rank-based, so a leak survives any increasing transform (a score the label was cut from, exp, log): Spearman
    correlation for regression; for classes, a shallow tree on the column alone, scored by cross-validation, which
    also catches a category that names the outcome. Thresholds and results: eval/leak_bench.py.
    """
    from sklearn.tree import DecisionTreeClassifier

    if task == "classification":
        if pd.api.types.is_numeric_dtype(s):
            x = s.fillna(s.median()).to_numpy().reshape(-1, 1)
        else:
            x = s.astype(str).astype("category").cat.codes.to_numpy().reshape(-1, 1)
        counts = y.value_counts()
        if counts.min() < 3:
            return None
        cv = StratifiedKFold(n_splits=min(5, int(counts.min())), shuffle=True, random_state=seed)
        tree = DecisionTreeClassifier(max_leaf_nodes=max(8, 4 * len(counts)), min_samples_leaf=3, random_state=seed)
        score = cross_val_score(tree, x, y, cv=cv, scoring="balanced_accuracy").mean()
        if score >= LEAK_SCORE:
            return f"alone predicts the class (balanced accuracy {score:.3f} in cross-validation): possible leakage"
        return None
    if not pd.api.types.is_numeric_dtype(s):
        return None
    rho = s.fillna(s.median()).rank().corr(y.rank())
    if abs(rho) >= LEAK_SCORE:
        return f"rank correlation {rho:.3f} with the target: possible leakage"
    return None


def preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Numbers scaled, categories one-hot, free text and image paths turned into embeddings (usta.embed)."""
    from .embed import ImageEmbedder, TextEmbedder, is_image, is_text

    num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    images = [c for c in X.columns if c not in num and is_image(X[c])]
    texts = [c for c in X.columns if c not in num and c not in images and is_text(X[c])]
    cat = [c for c in X.columns if c not in num and c not in images and c not in texts]
    extra = [(f"text:{c}", TextEmbedder(), [c]) for c in texts] + [(f"image:{c}", ImageEmbedder(), [c]) for c in images]
    return ColumnTransformer(
        extra + [
            ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=5)),
                    ]
                ),
                cat,
            ),
        ]
    )


def models(task: str, seed: int) -> dict:
    if task == "classification":
        return {
            "dummy (majority class)": DummyClassifier(strategy="prior"),
            "logistic regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
            "random forest": RandomForestClassifier(
                n_estimators=300, random_state=seed, n_jobs=-1, class_weight="balanced"
            ),
            "gradient boosting": HistGradientBoostingClassifier(random_state=seed),
        }
    return {
        "dummy (mean)": DummyRegressor(),
        "ridge regression": Ridge(alpha=1.0),
        "random forest": RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=-1),
        "gradient boosting": HistGradientBoostingRegressor(random_state=seed),
    }


def metrics(task: str, y, pred, proba=None) -> dict[str, float]:
    if task == "classification":
        out = {"balanced_accuracy": balanced_accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro")}
        if proba is not None and proba.shape[1] == 2:
            out["roc_auc"] = roc_auc_score(y, proba[:, 1])
            out["brier"] = brier_score_loss(y, proba[:, 1])
        elif proba is not None:
            out["roc_auc"] = roc_auc_score(y, proba, multi_class="ovr")
        return out
    return {
        "mae": mean_absolute_error(y, pred),
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "r2": r2_score(y, pred),
    }


@dataclass
class Report:
    profile: Profile
    cv: dict[str, tuple[float, float]]  # model -> (mean, sd) of the CV score
    scoring: str
    best: str
    test: dict[str, float]
    test_ci: dict[str, tuple[float, float]]
    importance: list[tuple[str, float]]
    split: str
    n_train: int
    n_test: int
    pipe: object = field(default=None, repr=False)  # the fitted best pipeline
    X_test: object = field(default=None, repr=False)
    y_test: object = field(default=None, repr=False)
    labels: list = field(default_factory=list)  # class names in code order (classification)
    X_train: object = field(default=None, repr=False)
    y_train: object = field(default=None, repr=False)


def run(
    df: pd.DataFrame,
    target: str,
    group: str | None = None,
    time: str | None = None,
    test_size: float = 0.2,
    seed: int = 17,
    folds: int = 5,
    boots: int = 1000,
) -> Report:
    df = df[df[target].notna()].reset_index(drop=True)
    prof = profile(df, target)
    prof.dropped = leakage(df, target, prof.task, group, time, seed)
    feats = [c for c in df.columns if c not in (target, group, time) and c not in prof.dropped]
    if not feats:
        raise ValueError("no usable feature columns left after the checks")
    X, y = df[feats], df[target]
    if prof.task == "classification":  # integer codes in a stable order
        labels = sorted(y.unique(), key=str)
        y = y.map({c: i for i, c in enumerate(labels)}).astype(int)
    if time:
        order = pd.to_datetime(df[time], errors="coerce").argsort(kind="stable")
        cut = int(len(df) * (1 - test_size))
        tr, te = order[:cut], order[cut:]
        split = f"by time ({time}): the last {test_size:.0%} as test"
    elif group:
        tr, te = next(GroupShuffleSplit(1, test_size=test_size, random_state=seed).split(X, y, df[group]))
        split = f"by group ({group}): no group on both sides"
    else:
        strat = y if prof.task == "classification" and y.value_counts().min() >= 2 else None
        tr, te = train_test_split(np.arange(len(df)), test_size=test_size, random_state=seed, stratify=strat)
        split = "stratified random" if strat is not None else "random"
    Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
    binary = prof.task == "classification" and ytr.nunique() == 2
    if binary:
        scoring = "roc_auc"
    else:
        scoring = "balanced_accuracy" if prof.task == "classification" else "neg_mean_absolute_error"
    if group and not time:
        cvs = GroupKFold(folds)
        groups = df[group].iloc[tr]
    else:
        cvs = (
            StratifiedKFold(folds, shuffle=True, random_state=seed)
            if prof.task == "classification"
            else KFold(folds, shuffle=True, random_state=seed)
        )
        groups = None
    cv = {}
    for name, est in models(prof.task, seed).items():
        pipe = Pipeline([("prep", preprocessor(Xtr)), ("model", est)])
        s = cross_val_score(pipe, Xtr, ytr, cv=cvs, scoring=scoring, groups=groups)
        cv[name] = (float(s.mean()), float(s.std()))
    best = max(cv, key=lambda k: cv[k][0])
    pipe = Pipeline([("prep", preprocessor(Xtr)), ("model", models(prof.task, seed)[best])]).fit(Xtr, ytr)
    pred = pipe.predict(Xte)
    proba = pipe.predict_proba(Xte) if prof.task == "classification" else None
    yte_eval = yte
    pred_eval = pred
    test = metrics(prof.task, yte_eval, pred_eval, proba)
    rng = np.random.default_rng(seed)
    yv, pv = np.asarray(yte_eval), np.asarray(pred_eval)
    pr = None if proba is None else np.asarray(proba)
    samples: dict[str, list[float]] = {k: [] for k in test}
    for _ in range(boots):
        i = rng.integers(0, len(yv), len(yv))
        if prof.task == "classification" and len(set(yv[i])) < 2:
            continue
        try:
            m = metrics(prof.task, yv[i], pv[i], None if pr is None else pr[i])
        except ValueError:
            continue
        for k, v in m.items():
            samples[k].append(v)
    ci = {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in samples.items() if v}
    imp = permutation_importance(pipe, Xte, yte, n_repeats=10, random_state=seed, scoring="roc_auc" if binary else None)
    ranked = sorted(zip(feats, imp.importances_mean, strict=True), key=lambda t: -t[1])
    return Report(prof, cv, scoring, best, test, ci, [(f, float(v)) for f, v in ranked], split, len(tr), len(te),
                  pipe, Xte, yte, labels if prof.task == "classification" else [], Xtr, ytr)

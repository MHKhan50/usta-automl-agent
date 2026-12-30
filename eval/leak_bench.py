"""How well does USTA's leakage check catch planted leaks, and how often does it wrongly drop an honest column?

    python eval/leak_bench.py            # about a minute; writes eval/results.json and figures/leak_bench.png

Five real datasets bundled with scikit-learn (no download). Into each, one leak at a time is planted, at several
strengths, with 10 random seeds:

  exact_copy       the target itself under another name
  noisy_copy       the target with a share of values corrupted (a recorded outcome with typing errors)
  monotone         an increasing transform of the target (e.g. a score from which the label was derived)
  id_column        a unique row number
  target_category  a category that names the outcome ("discharged_alive" / "died")

The honest columns of each dataset are the negatives: any of them dropped is a false alarm. Leaks weaker than the
detector's threshold are reported by strength, so the curve shows where detection stops, not one flattering number.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import datasets

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from usta.core import leakage, task_of  # noqa: E402

SETS = {
    "breast_cancer": lambda: datasets.load_breast_cancer(as_frame=True).frame,
    "wine": lambda: datasets.load_wine(as_frame=True).frame,
    "iris": lambda: datasets.load_iris(as_frame=True).frame,
    "diabetes": lambda: datasets.load_diabetes(as_frame=True).frame,
    "digits_subset": lambda: datasets.load_digits(as_frame=True).frame.iloc[:, -17:],  # 16 pixels + target
}
# Held out: never used while choosing the detector or its threshold. Synthetic sets with very strong but honest
# features (class_sep 2.5, low noise), the hardest case for false alarms.
HELD_OUT = {
    "synthetic_strong_classes": lambda: _synth_cls(),
    "synthetic_friedman_regression": lambda: _synth_reg(),
}


def _synth_cls() -> pd.DataFrame:
    X, y = datasets.make_classification(
        n_samples=600, n_features=12, n_informative=6, class_sep=2.5, n_classes=3, random_state=7
    )
    return pd.DataFrame(X, columns=[f"f{i}" for i in range(12)]).assign(target=y)


def _synth_reg() -> pd.DataFrame:
    X, y = datasets.make_friedman1(n_samples=600, n_features=10, noise=0.1, random_state=7)
    return pd.DataFrame(X, columns=[f"f{i}" for i in range(10)]).assign(target=y)


STRENGTHS = [0.0, 0.002, 0.01, 0.05, 0.15]  # share of rows corrupted in noisy_copy
SEEDS = range(10)


def plant(df: pd.DataFrame, kind: str, strength: float, rng: np.random.Generator) -> pd.DataFrame:
    df = df.copy()
    y = df["target"]
    reg = task_of(y) == "regression"
    if kind == "exact_copy":
        df["leak"] = y.values
    elif kind == "noisy_copy":
        v = y.to_numpy(dtype=float).copy()
        idx = rng.random(len(v)) < strength
        v[idx] = rng.permutation(v)[idx] if not reg else v[idx] + rng.normal(0, v.std(), idx.sum())
        df["leak"] = v
    elif kind == "monotone":
        df["leak"] = np.exp(y.to_numpy(dtype=float) / (y.std() or 1)) + rng.normal(0, 1e-6, len(y))
    elif kind == "id_column":
        df["leak"] = rng.permutation(len(df))
    elif kind == "target_category":
        df["leak"] = "outcome_" + y.astype(str)
    return df


def main() -> None:
    rows = []
    for name, load in {**SETS, **HELD_OUT}.items():
        base = load()
        honest = [c for c in base.columns if c != "target"]
        task = task_of(base["target"])
        for kind in ("exact_copy", "noisy_copy", "monotone", "id_column", "target_category"):
            if kind == "target_category" and task == "regression":
                continue
            for s in STRENGTHS if kind == "noisy_copy" else [0.0]:
                for seed in SEEDS:
                    rng = np.random.default_rng(seed)
                    df = plant(base, kind, s, rng)
                    dropped = leakage(df, "target", task, None, None)
                    rows.append(
                        {
                            "held_out": name in HELD_OUT,
                            "dataset": name,
                            "task": task,
                            "kind": kind,
                            "strength": s,
                            "seed": seed,
                            "caught": "leak" in dropped,
                            "false_alarms": sum(c in dropped for c in honest),
                            "honest": len(honest),
                        }
                    )
    allr = pd.DataFrame(rows)
    ho = allr[allr.held_out]
    r = allr[~allr.held_out]
    by_kind = (r[r.strength == 0].groupby("kind")["caught"].mean()).round(3).to_dict()
    curve = r[r.kind == "noisy_copy"].groupby("strength")["caught"].mean().round(3).to_dict()
    fa = r.groupby("dataset").apply(lambda g: g.false_alarms.sum() / g.honest.sum(), include_groups=False)
    out = {
        "runs": len(r),
        "detection_by_kind": by_kind,
        "noisy_copy_detection_by_corruption": curve,
        "false_alarm_rate_by_dataset": fa.round(4).to_dict(),
        "false_alarm_rate_overall": round(r.false_alarms.sum() / r.honest.sum(), 4),
        "held_out": {
            "runs": len(ho),
            "detection_by_kind": ho[ho.strength == 0].groupby("kind")["caught"].mean().round(3).to_dict(),
            "noisy_copy_detection_by_corruption": ho[ho.kind == "noisy_copy"]
            .groupby("strength")["caught"]
            .mean()
            .round(3)
            .to_dict(),
            "false_alarm_rate": round(ho.false_alarms.sum() / ho.honest.sum(), 4),
        },
    }
    (ROOT / "eval" / "results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    figure(out)


def figure(out: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, yellow, green, red = "#1F5AA6", "#F2B705", "#5BAE5B", "#D62828"
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    k = out["detection_by_kind"]
    names = list(k)
    ax[0].barh(names, [k[n] * 100 for n in names], color=[green if k[n] >= 0.95 else yellow for n in names])
    ax[0].set_xlim(0, 100)
    ax[0].set_xlabel("planted leaks caught (%)")
    ax[0].set_title("Detection by kind of leak")
    c = out["noisy_copy_detection_by_corruption"]
    xs = [float(x) * 100 for x in c]
    ax[1].plot(xs, [v * 100 for v in c.values()], "o-", color=blue, label="noisy copy caught")
    ax[1].axhline(
        out["false_alarm_rate_overall"] * 100,
        color=red,
        ls="--",
        label=f"honest columns dropped ({out['false_alarm_rate_overall'] * 100:.1f}%)",
    )
    ax[1].set_xlabel("rows corrupted in the leaked copy (%)")
    ax[1].set_ylabel("%")
    ax[1].set_ylim(-3, 103)
    ax[1].set_title("Where detection stops")
    ax[1].legend(frameon=False)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "leak_bench.png", dpi=150)


if __name__ == "__main__":
    main()

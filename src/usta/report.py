"""The report: what was checked, what was left out and why, the baselines with CV spread, and the test score."""

from __future__ import annotations

from pathlib import Path

from .core import Report


def markdown(r: Report, target: str) -> str:
    p = r.profile
    miss = sorted(((c, v["missing"]) for c, v in p.columns.items() if v["missing"] > 0), key=lambda t: -t[1])
    out = [
        f"# USTA report: predicting `{target}` ({p.task})",
        "",
        f"{p.rows:,} rows, {len(p.columns) - 1} candidate features. Split: {r.split}; "
        f"{r.n_train:,} train, {r.n_test:,} test.",
        "",
        "## Data checks",
        "",
    ]
    out += ["- Missing values: " + (", ".join(f"`{c}` {v:.0%}" for c, v in miss[:8]) if miss else "none")]
    if p.dropped:
        out += ["- Left out before modelling:"] + [f"  - `{c}`: {why}" for c, why in p.dropped.items()]
    else:
        out += ["- No leakage or ID columns found."]
    out += ["", f"## Baselines (5-fold CV on train, {r.scoring})", "", "| Model | Mean | SD |", "|---|---|---|"]
    for m, (mean, sd) in sorted(r.cv.items(), key=lambda t: -t[1][0]):
        out.append(f"| {m}{' (best)' if m == r.best else ''} | {mean:.3f} | {sd:.3f} |")
    out += ["", f"## Test set ({r.best}, scored once)", "", "| Metric | Value | 95% CI |", "|---|---|---|"]
    for k, v in r.test.items():
        lo, hi = r.test_ci.get(k, (float("nan"), float("nan")))
        out.append(f"| {k} | {v:.3f} | [{lo:.3f}, {hi:.3f}] |")
    out += ["", "## Most useful features (permutation importance on test)", ""]
    out += [f"{i}. `{f}` ({v:+.3f})" for i, (f, v) in enumerate(r.importance[:10], 1)]
    out += [
        "",
        "This is a baseline, not a final model: check the left-out columns with someone who knows the data.",
        "",
    ]
    return "\n".join(out)


def figures(r: Report, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    names = sorted(r.cv, key=lambda k: r.cv[k][0])
    axes[0].barh(
        names,
        [r.cv[n][0] for n in names],
        xerr=[r.cv[n][1] for n in names],
        color=["#D62828" if n == r.best else "#1F5AA6" for n in names],
        capsize=3,
    )
    axes[0].set_xlabel(f"CV {r.scoring} (mean ± SD)")
    top = r.importance[:10][::-1]
    axes[1].barh([f for f, _ in top], [v for _, v in top], color="#5BAE5B")
    axes[1].set_xlabel("permutation importance on test")
    for ax in axes:
        ax.grid(axis="x", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "usta_report.png", dpi=170)
    plt.close(fig)

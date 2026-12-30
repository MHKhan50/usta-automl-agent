"""usta DATA.csv --target COLUMN [--group COLUMN] [--time COLUMN] [--out out]"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .core import run
from .report import figures, markdown


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="usta", description="Careful baseline report from one CSV")
    p.add_argument("data", type=Path)
    p.add_argument("--target", required=True)
    p.add_argument("--group", help="e.g. patient_id: keeps each group on one side of the split")
    p.add_argument("--time", help="date column: the latest rows become the test set")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--out", type=Path, default=Path("out"))
    a = p.parse_args(argv)
    df = pd.read_csv(a.data)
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


if __name__ == "__main__":
    raise SystemExit(main())

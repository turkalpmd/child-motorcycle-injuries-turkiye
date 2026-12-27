"""Reading data layers, writing tables and figures, and run logs."""
import datetime as dt

import pandas as pd

from .config import EXPECTED, FIGURES, LOGS, PROC, TABLES


def read_layer(name, columns=None):
    """Read one analysis layer (see scripts 01-04 and 06)."""
    return pd.read_parquet(PROC / f"{name}.parquet", columns=columns)


def jsonstat_long(d):
    """JSON-stat 2.0 (Eurostat, TurkStat) to a long table; empty cells are skipped."""
    ids, size = d["id"], d["size"]
    cats = []
    for k in ids:
        ix = d["dimension"][k]["category"]["index"]
        cats.append(list(ix) if isinstance(ix, list) else [c for c, _ in sorted(ix.items(), key=lambda x: x[1])])
    val = d["value"]
    val = {int(k): v for k, v in val.items()} if isinstance(val, dict) else dict(enumerate(val))
    step = [1] * len(size)
    for i in range(len(size) - 2, -1, -1):
        step[i] = step[i + 1] * size[i + 1]
    rows = [[cats[i][(flat // step[i]) % size[i]] for i in range(len(size))] + [v]
            for flat, v in val.items() if v is not None]
    return pd.DataFrame(rows, columns=ids + ["value"])


def write_table(df, name):
    """Write a table to output/tables/t_<name>.csv."""
    path = TABLES / f"t_{name}.csv"
    df.to_csv(path, index=False)
    print(f"  -> {path.name}  ({len(df)} x {df.shape[1]})")


def save_fig(fig, name, dpi=300):
    """Write a figure to output/figures/<name>.png."""
    fig.savefig(FIGURES / f"{name}.png", dpi=dpi, bbox_inches="tight", facecolor="white")
    print(f"  -> {name}.png")


def check_counts(**counts):
    """Stop if a record count differs from the count reported in the article."""
    bad = {k: (v, EXPECTED[k]) for k, v in counts.items() if v != EXPECTED[k]}
    if bad:
        raise SystemExit("Record counts do not match: " + "; ".join(f"{k}={v} (expected {e})" for k, (v, e) in bad.items()))
    print("  counts match: " + " ".join(f"{k}={v:,}" for k, v in counts.items()))


class log_block:
    """Context manager that prints messages and saves them to output/logs/<name>.log."""

    def __init__(self, name):
        self.name, self.lines = name, []

    def __enter__(self):
        self.t0 = dt.datetime.now()
        print(f"=== {self.name}")
        return self

    def add(self, *msg):
        line = " ".join(str(m) for m in msg)
        self.lines.append(line)
        print(line)

    def __exit__(self, *exc):
        sec = (dt.datetime.now() - self.t0).total_seconds()
        (LOGS / f"{self.name}.log").write_text("\n".join(self.lines) + "\n")
        print(f"=== done ({sec:.0f} s)")
        return False

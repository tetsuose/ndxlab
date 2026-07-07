"""Sensitivity grid: can ANY reasonable reading of the article's rules reach
its headline numbers (avg IRR 34%, avg MDD -52%, avg multiple 119x)?

Variants:
  base        expanding CAPE percentile since 1871, 5-day smoothing
  cape30y     CAPE percentile over a rolling 30-year window
  raw         no smoothing (raw previous close)
  cape30y+raw both
Each also run with an 'ammo on small bottom' aggressive flavor.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import build_master
from strategies import Params, dca, three_signal

STARTS = ["2000-01-01", "2005-01-01", "2010-01-01", "2015-01-01", "2020-01-01"]
END = "2026-06-30"

VARIANTS = {
    "base": dict(cape_window_months=None, smooth=5),
    "cape30y": dict(cape_window_months=360, smooth=5),
    "raw": dict(cape_window_months=None, smooth=1),
    "cape30y+raw": dict(cape_window_months=360, smooth=1),
}


def main() -> None:
    rows = []
    for vname, kw in VARIANTS.items():
        df, _ = build_master(end=END, **kw)
        for start in STARTS:
            r = three_signal(df, start, END, Params())
            m = r.metrics()
            n_big = int(r.events.action.str.startswith("BIG").sum())
            base_contrib = 10_000 * len(r.events)
            rows.append({
                "variant": vname, "start": start[:4], "irr_pct": m["irr_pct"],
                "mdd_pct": m["mdd_pct"], "multiple": m["multiple"],
                "mult_on_base": m["terminal"] / base_contrib, "n_big_bottom": n_big,
            })
    out = pd.DataFrame(rows)
    piv = out.pivot_table(index="variant", columns="start",
                          values=["irr_pct", "mdd_pct", "n_big_bottom"]).round(1)
    print(piv.to_string())
    print("\naverages per variant:")
    print(out.groupby("variant")[["irr_pct", "mdd_pct", "multiple", "mult_on_base"]]
          .mean().round(2).to_string())
    out.to_csv(Path(__file__).resolve().parent.parent / "results" / "sensitivity.csv", index=False)


if __name__ == "__main__":
    main()

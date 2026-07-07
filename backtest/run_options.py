"""Run the option-overlay strategy matrix across the five start years."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import build_master
from options import OptionsMarket
from opt_strategies import (collar, covered_call, csp_entry, defended_leverage,
                            leaps_dca, protective_put, sqqq_mix, tqqq_tail_hedge)
from strategies import dca

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

STARTS = ["2000-01-01", "2005-01-01", "2010-01-01", "2015-01-01", "2020-01-01"]
END = "2026-06-30"


def main() -> None:
    df, _ = build_master(end=END)
    mkt = OptionsMarket(df)  # atm_adjust=-3pts, calibrated vs real BXN

    def runners(start):
        return [
            dca(df, "qqq", start, END),
            covered_call(df, mkt, start, END, otm=0.05),
            covered_call(df, mkt, start, END, otm=0.02),
            csp_entry(df, mkt, start, END, otm=0.02),
            protective_put(df, mkt, start, END, otm=0.10, tenor_m=3),
            protective_put(df, mkt, start, END, otm=0.05, tenor_m=1),
            collar(df, mkt, start, END, put_otm=0.10, call_otm=0.05),
            dca(df, "tqqq", start, END),
            tqqq_tail_hedge(df, mkt, start, END, otm=0.15, coverage=1.0),
            tqqq_tail_hedge(df, mkt, start, END, otm=0.15, coverage=3.0),
            tqqq_tail_hedge(df, mkt, start, END, otm=0.25, coverage=3.0),
            sqqq_mix(df, start, END, w=0.15),
            leaps_dca(df, mkt, start, END, itm=0.20),
            leaps_dca(df, mkt, start, END, itm=0.10),
            defended_leverage(df, mkt, start, END, call_frac=0.30),
            defended_leverage(df, mkt, start, END, call_frac=0.50),
        ]

    rows = []
    for start in STARTS:
        year = start[:4]
        for r in runners(start):
            m = r.metrics()
            m["calmar"] = m["irr_pct"] / abs(m["mdd_pct"]) if m["mdd_pct"] else float("nan")
            rows.append(m)
            print(f"{year} {m['strategy']:<28}: IRR {m['irr_pct']:6.2f}%  MDD {m['mdd_pct']:7.2f}%  "
                  f"mult {m['multiple']:6.2f}x  calmar {m['calmar']:.2f}")

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "options_summary.csv", index=False)
    avg = out.groupby("strategy")[["irr_pct", "mdd_pct", "multiple", "calmar"]].mean()
    avg = avg.sort_values("calmar", ascending=False)
    print("\n=== five-start averages, sorted by Calmar (IRR/|MDD|) ===")
    print(avg.round(2).to_string())
    avg.to_csv(RESULTS / "options_summary_avg.csv")


if __name__ == "__main__":
    main()

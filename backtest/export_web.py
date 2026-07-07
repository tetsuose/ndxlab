"""Export backtest results as site/data.json for the static dashboard."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import build_master
from strategies import Params, dca, three_signal

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
SITE.mkdir(exist_ok=True)

STARTS = ["2000-01-01", "2005-01-01", "2010-01-01", "2015-01-01", "2020-01-01"]
END = "2026-06-30"


def monthly(s: pd.Series) -> list[list]:
    m = s.resample("ME").last().dropna()
    return [[d.strftime("%Y-%m"), round(float(v))] for d, v in m.items()]


def main() -> None:
    df, diag = build_master(end=END)

    out = {"end": END, "monthly_usd": 10000, "calibration": diag,
           "generated": pd.Timestamp.now().strftime("%Y-%m-%d"),
           "starts": {}}

    for start in STARTS:
        year = start[:4]
        r_qqq = dca(df, "qqq", start, END)
        r_tqqq = dca(df, "tqqq", start, END)
        r_sig = three_signal(df, start, END, Params())

        entry = {"strategies": {}, "curves": {}, "events": []}
        for key, r in [("qqq", r_qqq), ("tqqq", r_tqqq), ("signal", r_sig)]:
            m = r.metrics()
            entry["strategies"][key] = {
                "irr_pct": round(m["irr_pct"], 2),
                "mdd_pct": round(m["mdd_pct"], 2),
                "contributions": round(m["contributions"]),
                "terminal": round(m["terminal"]),
                "multiple": round(m["multiple"], 2),
                "vs_qqq": round(r.terminal / r_qqq.terminal, 2),
            }
            entry["curves"][key] = monthly(r.values)

        ev = r_sig.events
        acts = ev[ev.action.str.split().str[0].isin(["BIG_BOTTOM", "FAST_CRASH"])]
        entry["events"] = [
            {"date": d.strftime("%Y-%m"), "action": a.split()[0]}
            for d, a in acts.action.items()
        ]
        counts = ev.action.str.split().str[0].value_counts().to_dict()
        entry["action_counts"] = counts
        out["starts"][year] = entry

    (SITE / "data.json").write_text(json.dumps(out, ensure_ascii=False))
    print(f"wrote {SITE / 'data.json'} ({(SITE / 'data.json').stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()

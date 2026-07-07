"""Cross-check the browser simulator (site/sim.js) against the Python engine.

The JS must produce the same value path as dynamic_convexity (TQQQ sleeve)
when fed the exported per-decision-day inputs. Run after export_web.py.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parent.parent

CASES = [
    ("2000-01-03", 10_000.0, 1_000_000.0),
    ("2015-07-01", 0.0, 1_000_000.0),
    ("2010-01-04", 10_000.0, 0.0),
]


def main() -> None:
    from combined import add_rolling_signals, dynamic_convexity
    from data import build_master, decision_days
    from options import OptionsMarket

    sim = json.loads((ROOT / "site" / "data.json").read_text())["sim"]
    months = sim["months"]

    df, _ = build_master(end=None, cape_window_months=360)
    df = add_rolling_signals(df)
    mkt = OptionsMarket(df)
    end = str(df.index[-1].date())

    failures = 0
    for start, monthly, initial in CASES:
        i0 = months.index(start)
        r = dynamic_convexity(df, mkt, start, end, sleeve="tqqq",
                              monthly=monthly, initial=initial)
        days = decision_days(df, start, end)
        py_vals = [float(r.values.loc[d]) for d in days]

        node = subprocess.run(
            ["node", "-e", f"""
const {{runSim}} = require({json.dumps(str(ROOT / 'site' / 'sim.js'))});
const sim = JSON.parse(require('fs').readFileSync({json.dumps(str(ROOT / 'site' / 'data.json'))})).sim;
const r = runSim(sim, {i0}, {monthly}, {initial});
console.log(JSON.stringify(r.vals));
"""],
            capture_output=True, text=True, check=True)
        js_vals = json.loads(node.stdout)

        assert len(js_vals) == len(py_vals), (len(js_vals), len(py_vals))
        worst = max(abs(a - b) / max(abs(b), 1.0) for a, b in zip(js_vals, py_vals))
        ok = worst < 2e-3
        failures += 0 if ok else 1
        print(f"{start} monthly={monthly:>7,.0f} initial={initial:>11,.0f}: "
              f"n={len(js_vals)}  worst rel diff {worst:.2e}  "
              f"terminal py {py_vals[-1]:,.0f} vs js {js_vals[-1]:,.0f}  "
              f"{'OK' if ok else 'FAIL'}")

    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()

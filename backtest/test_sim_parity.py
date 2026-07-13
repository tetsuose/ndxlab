"""Cross-check the browser simulator (site/sim.js) against the Python engine.

The JS must produce the same value path as strategies.constant_mix (the live
plan since 2026-07: w in QQQ, rest in T-bills, rebalanced on every decision
day) when fed the exported per-decision-day inputs. Run after export_web.py.

Parity covers the decision-day value path — the Python engine values daily,
so its series is sampled at the decision days the JS engine iterates over.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parent.parent

BUDGET = 1_000_000.0

# (start, w)
CASES = [
    ("2000-01-03", 0.75),   # dot-com top: the insurance case
    ("2010-01-04", 0.70),
    ("2015-07-01", 0.80),
    ("2021-11-01", 0.75),   # 2021 peak
    ("2000-01-03", 1.00),   # degenerate: all equity, no cash leg
]


def main() -> None:
    from data import build_master, decision_days
    from strategies import constant_mix

    sim = json.loads((ROOT / "site" / "data.json").read_text())["sim"]
    months = sim["months"]

    df, _ = build_master(end=None, cape_window_months=360)
    end = str(df.index[-1].date())

    failures = 0
    for start, w in CASES:
        i0 = months.index(start)
        r = constant_mix(df, start, end, w=w, budget=BUDGET)
        days = decision_days(df, start, end)
        py_vals = [float(r.values.loc[d]) for d in days]

        node = subprocess.run(
            ["node", "-e", f"""
const {{runSim}} = require({json.dumps(str(ROOT / 'site' / 'sim.js'))});
const sim = JSON.parse(require('fs').readFileSync({json.dumps(str(ROOT / 'site' / 'data.json'))})).sim;
const r = runSim(sim, {i0}, {BUDGET}, {w});
console.log(JSON.stringify({{vals: r.vals, alloc: r.alloc}}));
"""],
            capture_output=True, text=True, check=True)
        js = json.loads(node.stdout)
        js_vals = js["vals"]

        assert len(js_vals) == len(py_vals), (len(js_vals), len(py_vals))
        worst = max(abs(a - b) / max(abs(b), 1.0) for a, b in zip(js_vals, py_vals))
        ok = worst < 2e-3

        # the two legs must add up to the terminal value
        alloc_ok = abs(js["alloc"]["qqq"] + js["alloc"]["cash"] - js_vals[-1]) < 1e-6

        good = ok and alloc_ok
        failures += 0 if good else 1
        print(f"{start} w={w:.2f}: n={len(js_vals)}  worst rel diff {worst:.2e}  "
              f"terminal py {py_vals[-1]:,.0f} vs js {js_vals[-1]:,.0f}  "
              f"alloc {'OK' if alloc_ok else 'FAIL'}  {'OK' if good else 'FAIL'}")

    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()

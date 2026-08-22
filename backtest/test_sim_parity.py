"""Cross-check the browser strategies against the Python reference engines.

The JS must match strategies.constant_mix for the reference fixed-mix rule and
both month-end 200-day SMA variants for multiple configurable risk-on weights.
The entry-mix variant must trade only when its signal state changes. Run after
export_web.py.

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

BUDGET = 100_000.0

# (start, w)
CASES = [
    ("2000-01-03", 0.75),   # dot-com top: the insurance case
    ("2010-01-04", 0.70),
    ("2015-07-01", 0.80),
    ("2021-11-01", 0.75),   # 2021 peak
    ("2000-01-03", 1.00),   # degenerate: all equity, no cash leg
]

TREND_CASES = [
    ("2000-01-03", 1.00),  # canonical Faber 100/0 rule
    ("2010-01-04", 0.75),  # configurable risk-on cap
    ("2021-11-01", 0.60),
]

ENTRY_MIX_CASES = [
    ("2000-01-03", 0.75),
    ("2010-01-04", 0.75),
    ("2021-11-01", 0.60),
]


def main() -> None:
    from data import build_master, decision_days
    from strategies import (
        constant_mix,
        month_end_200_day_trend,
        month_end_200_day_trend_entry_mix,
    )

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

    for start, w in TREND_CASES:
        i0 = months.index(start)
        r = month_end_200_day_trend(
            df,
            start,
            end,
            budget=BUDGET,
            risk_on_weight=w,
            transaction_cost_bps=10.0,
        )
        days = decision_days(df, start, end)
        py_vals = [float(r.values.loc[d]) for d in days]

        node = subprocess.run(
            ["node", "-e", f"""
const {{runSim}} = require({json.dumps(str(ROOT / 'site' / 'sim.js'))});
const sim = JSON.parse(require('fs').readFileSync({json.dumps(str(ROOT / 'site' / 'data.json'))})).sim;
const r = runSim(sim, {i0}, {BUDGET}, {w}, 'trend200');
console.log(JSON.stringify({{vals: r.vals, alloc: r.alloc}}));
"""],
            capture_output=True, text=True, check=True
        )
        js = json.loads(node.stdout)
        js_vals = js["vals"]
        assert len(js_vals) == len(py_vals), (len(js_vals), len(py_vals))
        worst = max(abs(a - b) / max(abs(b), 1.0) for a, b in zip(js_vals, py_vals))
        alloc_ok = abs(js["alloc"]["qqq"] + js["alloc"]["cash"] - js_vals[-1]) < 1e-6
        good = worst < 2e-3 and alloc_ok
        failures += 0 if good else 1
        print(f"{start} trend200 w={w:.2f}: n={len(js_vals)}  worst rel diff {worst:.2e}  "
              f"terminal py {py_vals[-1]:,.0f} vs js {js_vals[-1]:,.0f}  "
              f"alloc {'OK' if alloc_ok else 'FAIL'}  {'OK' if good else 'FAIL'}")

    for start, w in ENTRY_MIX_CASES:
        i0 = months.index(start)
        r = month_end_200_day_trend_entry_mix(
            df,
            start,
            end,
            budget=BUDGET,
            risk_on_weight=w,
            transaction_cost_bps=10.0,
        )
        days = decision_days(df, start, end)
        py_vals = [float(r.values.loc[d]) for d in days]

        node = subprocess.run(
            ["node", "-e", f"""
const {{runSim}} = require({json.dumps(str(ROOT / 'site' / 'sim.js'))});
const sim = JSON.parse(require('fs').readFileSync({json.dumps(str(ROOT / 'site' / 'data.json'))})).sim;
const r = runSim(sim, {i0}, {BUDGET}, {w}, 'trend200_entry');
console.log(JSON.stringify({{vals: r.vals, alloc: r.alloc, ledger: r.ledger}}));
"""],
            capture_output=True, text=True, check=True
        )
        js = json.loads(node.stdout)
        js_vals = js["vals"]
        assert len(js_vals) == len(py_vals), (len(js_vals), len(py_vals))
        worst = max(abs(a - b) / max(abs(b), 1.0) for a, b in zip(js_vals, py_vals))
        alloc_ok = abs(js["alloc"]["qqq"] + js["alloc"]["cash"] - js_vals[-1]) < 1e-6
        hold_ok = all(
            abs(row["amt"]) < 1e-6 and abs(row["cost"]) < 1e-6
            for row in js["ledger"]
            if row["act"] in {"TREND_HOLD_QQQ", "TREND_HOLD_CASH"}
        )
        entry_ok = all(
            abs(row["targetWeight"] - w) < 1e-12
            for row in js["ledger"]
            if row["act"] in {"TREND_DEPLOY_QQQ", "TREND_ENTER"}
        )
        exit_ok = all(
            abs(row["targetWeight"]) < 1e-12
            for row in js["ledger"]
            if row["act"] in {"TREND_DEPLOY_CASH", "TREND_EXIT"}
        )
        good = worst < 2e-3 and alloc_ok and hold_ok and entry_ok and exit_ok
        failures += 0 if good else 1
        print(f"{start} trend200_entry w={w:.2f}: n={len(js_vals)}  worst rel diff {worst:.2e}  "
              f"terminal py {py_vals[-1]:,.0f} vs js {js_vals[-1]:,.0f}  "
              f"holds {'OK' if hold_ok else 'FAIL'}  transitions "
              f"{'OK' if entry_ok and exit_ok else 'FAIL'}  {'OK' if good else 'FAIL'}")

    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()

"""Cross-check the browser simulator (site/sim.js) against the Python engine.

The JS must produce the same value path as dynamic_convexity (TQQQ sleeve)
when fed the exported per-decision-day inputs. Run after export_web.py.

Scope note: parity covers the STRATEGY PORTFOLIO path (QQQ + TQQQ sleeve +
reserve) — the quantity both engines compute. The off-strategy cash pool
(un-invested budget compounding at the t-bill factor, JS `opts.budget`) is
implemented only in site/sim.js; it is checked here against an independent
re-derivation from the exported res_factor array, not against the Python
engine.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parent.parent

# (start, monthly, initial, k_months, last_extra)
CASES = [
    ("2000-01-03", 10_000.0, 1_000_000.0, None, 0.0),
    ("2015-07-01", 0.0, 1_000_000.0, None, 0.0),
    ("2010-01-04", 10_000.0, 0.0, None, 0.0),
    # contributions stop after 24 decision days, strategy keeps running
    ("2000-01-03", 10_000.0, 0.0, 24, 0.0),
    # the tracked $1M plan shape: first month 186,700 + 13,300 = 200,000,
    # then 13,300/month through decision day 60, +2,000 in the last one
    ("2010-01-04", 13_300.0, 186_700.0, 61, 2_000.0),
]

PLAN_BUDGET = 1_000_000.0


def pool_path(sim: dict, i0: int, monthly: float, initial: float,
              k: int | None, last_extra: float, budget: float) -> list[float]:
    """Independent replica of the JS off-strategy cash pool accounting."""
    pool = budget
    out = []
    for i in range(i0, len(sim["months"])):
        if i > i0:
            pool *= sim["res_factor"][i - 1]
        kk = i - i0
        m = (monthly if (k is None or kk < k) else 0.0) \
            + (initial if kk == 0 else 0.0) \
            + (last_extra if (k is not None and kk == k - 1) else 0.0)
        pool -= m
        out.append(pool)
    return out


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
    for start, monthly, initial, k_months, last_extra in CASES:
        i0 = months.index(start)
        r = dynamic_convexity(df, mkt, start, end, sleeve="tqqq",
                              monthly=monthly, initial=initial,
                              k_months=k_months, last_extra=last_extra)
        days = decision_days(df, start, end)
        py_vals = [float(r.values.loc[d]) for d in days]

        opts = {"budget": PLAN_BUDGET}
        if k_months is not None:
            opts["kMonths"] = k_months
            opts["lastExtra"] = last_extra
        node = subprocess.run(
            ["node", "-e", f"""
const {{runSim}} = require({json.dumps(str(ROOT / 'site' / 'sim.js'))});
const sim = JSON.parse(require('fs').readFileSync({json.dumps(str(ROOT / 'site' / 'data.json'))})).sim;
const r = runSim(sim, {i0}, {monthly}, {initial}, {json.dumps(opts)});
console.log(JSON.stringify({{vals: r.vals, pool: r.pool, contributed: r.contributed}}));
"""],
            capture_output=True, text=True, check=True)
        js = json.loads(node.stdout)
        js_vals = js["vals"]

        assert len(js_vals) == len(py_vals), (len(js_vals), len(py_vals))
        worst = max(abs(a - b) / max(abs(b), 1.0) for a, b in zip(js_vals, py_vals))
        ok = worst < 2e-3

        # contributions must match the schedule exactly
        exp_contrib = sum(-cf for _, cf in r.cashflows)
        contrib_ok = abs(js["contributed"] - exp_contrib) < 1e-6

        # JS-only pool vs independent replica
        ref_pool = pool_path(sim, i0, monthly, initial, k_months, last_extra, PLAN_BUDGET)
        pool_worst = max(abs(a - b) / max(abs(b), 1.0)
                         for a, b in zip(js["pool"], ref_pool))
        pool_ok = pool_worst < 1e-9

        good = ok and contrib_ok and pool_ok
        failures += 0 if good else 1
        print(f"{start} monthly={monthly:>7,.0f} initial={initial:>9,.0f} "
              f"k={str(k_months):>4} extra={last_extra:>5,.0f}: "
              f"n={len(js_vals)}  worst rel diff {worst:.2e}  "
              f"contrib {js['contributed']:,.0f}{'==' if contrib_ok else '!='}{exp_contrib:,.0f}  "
              f"pool diff {pool_worst:.1e}  "
              f"terminal py {py_vals[-1]:,.0f} vs js {js_vals[-1]:,.0f}  "
              f"{'OK' if good else 'FAIL'}")

    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()

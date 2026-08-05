"""Round 9: replace the 75/25 QQQ sleeve with TQQQ or 12-month ATM calls?

Same shape as the hypothetical reference model: $100k lump-sum on the first decision day,
monthly rebalance back to the target weight, cash earns the 3M T-bill daily.
Five starts (2000/2005/2010/2015/2020), end 2026-06-30.

Grid:
  QQQ  w in {0.75 (reference), 1.00}
  TQQQ w in {0.25 (beta-matched 0.75x), 0.35, 0.50, 0.75 (naive replacement)}
  cash + f in {0.15, 0.30} of value in 12m ATM QQQ calls, rolled every 6
  months (sleeve rebalanced to f at each roll), marked to model daily.
  Call variants are rerun with atm_adjust=-0.01 (+3 vol pt long-IV stress,
  the round-2 sensitivity that killed the fake convexity edge).

The final call roll uses a shorter stub expiring on the last decision day
instead of leaving a cash tail (matters for the 2020 start).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import build_master, decision_days
from options import OptionPos, OptionsMarket, _norm_cdf
from strategies import Result

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

STARTS = ["2000-01-01", "2005-01-01", "2010-01-01", "2015-01-01", "2020-01-01"]
END = "2026-06-30"
BUDGET = 100_000.0


def cm_asset(df: pd.DataFrame, asset: str, start: str, w: float, name: str) -> Result:
    """Lump-sum constant mix on any asset column (strategies.constant_mix
    generalized beyond QQQ)."""
    days = decision_days(df, start, END)
    dayset = set(days)
    idx = df.index[(df.index >= days[0]) & (df.index <= pd.Timestamp(END))]
    sh = w * BUDGET / float(df.at[days[0], asset])
    cash = (1 - w) * BUDGET
    values = pd.Series(0.0, index=idx)
    for d in idx:
        if d != days[0]:
            cash *= (1.0 + float(df.at[d, "tbill"])) ** (1 / 252)
        px = float(df.at[d, asset])
        v = sh * px + cash
        if d in dayset and d != days[0]:
            sh = w * v / px
            cash = (1 - w) * v
        values.loc[d] = v
    return Result(name, start, values, [(days[0], -BUDGET)])


def cm_calls(df: pd.DataFrame, mkt: OptionsMarket, start: str, frac: float,
             roll_m: int = 6, tenor_m: int = 12, name: str | None = None) -> Result:
    """Lump-sum cash floor + `frac` of value in 12m ATM QQQ calls."""
    days = decision_days(df, start, END)
    dayset = set(days)
    day_i = {d: i for i, d in enumerate(days)}
    idx = df.index[(df.index >= days[0]) & (df.index <= pd.Timestamp(END))]

    cash = BUDGET
    positions: list[OptionPos] = []
    values = pd.Series(0.0, index=idx)
    exposures = []  # delta-notional / portfolio value at each roll

    for d in idx:
        if d != days[0]:
            cash *= (1.0 + float(df.at[d, "tbill"])) ** (1 / 252)
        if d in dayset:
            i = day_i[d]
            keep = []
            for p in positions:
                if d >= p.expiry:
                    cash += p.n * mkt.settle(p.expiry, p)
                else:
                    keep.append(p)
            positions = keep
            if i % roll_m == 0:
                for p in positions:
                    cash += p.n * mkt.trade_price(d, p.kind, p.K, p.expiry, "sell")
                positions = []
                exp = days[min(i + tenor_m, len(days) - 1)]
                if exp > d:
                    S = float(mkt.spot.loc[d])
                    budget = cash * frac
                    prem = mkt.trade_price(d, "call", S, exp, "buy")
                    n = budget / prem
                    T = (exp - d).days / 365.0
                    iv = mkt.iv(d, S, T)
                    r, q = float(mkt.r.loc[d]), float(mkt.divy.loc[d])
                    d1 = (r - q + 0.5 * iv * iv) * T / (iv * math.sqrt(T))
                    exposures.append(n * math.exp(-q * T) * _norm_cdf(d1) * S / cash)
                    positions.append(OptionPos("call", S, exp, n))
                    cash -= budget
        values.loc[d] = cash + mkt.mtm(d, positions)

    res = Result(name or f"现金+{frac:.0%} ATM Call(12月期)", start, values,
                 [(days[0], -BUDGET)])
    res.diag["avg_delta_exposure"] = sum(exposures) / len(exposures)
    return res


def main() -> None:
    df, _ = build_master(end=END)
    mkt = OptionsMarket(df)                          # calibrated atm_adjust=-0.04
    mkt_rich = OptionsMarket(df, atm_adjust=-0.01)   # +3 vol pt long-IV stress

    def runners(start):
        out = [cm_asset(df, "qqq", start, w, f"CM QQQ {int(w * 100)}/{int(100 - w * 100)}")
               for w in (0.75, 1.00)]
        out += [cm_asset(df, "tqqq", start, w, f"CM TQQQ {int(w * 100)}/{int(100 - w * 100)}")
                for w in (0.25, 0.35, 0.50, 0.75)]
        for frac in (0.15, 0.30):
            out.append(cm_calls(df, mkt, start, frac))
            out.append(cm_calls(df, mkt_rich, start, frac,
                                name=f"现金+{frac:.0%} Call [IV+3pt]"))
        return out

    rows = []
    for start in STARTS:
        year = start[:4]
        for r in runners(start):
            m = r.metrics()
            m["calmar"] = m["irr_pct"] / abs(m["mdd_pct"])
            if "avg_delta_exposure" in r.diag:
                m["avg_delta_exposure"] = r.diag["avg_delta_exposure"]
            rows.append(m)
            print(f"{year} {m['strategy']:<28}: IRR {m['irr_pct']:6.2f}%  MDD {m['mdd_pct']:7.2f}%  "
                  f"mult {m['multiple']:6.2f}x  calmar {m['calmar']:.2f}")

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "lev_mix.csv", index=False)
    avg = out.groupby("strategy")[["irr_pct", "mdd_pct", "multiple", "calmar"]].mean()
    avg = avg.sort_values("calmar", ascending=False)
    print("\n=== five-start averages, sorted by Calmar (IRR/|MDD|) ===")
    print(avg.round(2).to_string())
    avg.to_csv(RESULTS / "lev_mix_avg.csv")


if __name__ == "__main__":
    main()

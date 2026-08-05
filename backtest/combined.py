"""Combined strategy: repaired three-signal framework + convex leverage sleeve.

Design rules were FIXED BEFORE running (no parameter mining). Each component
comes from an earlier, independently-established finding:

  repaired signals (from docs/reproduction.md):
    - CAPE percentile on a ROLLING 30-year window (the expanding-since-1871
      version never fired after 1990)
    - drawdown vs the ROLLING 2-year high (the all-time-high version stayed
      lit for 13 straight years after 2000)
    - VIX 5-day mean > 40 (unchanged)
  clean capital accounting (from docs/reproduction.md):
    - contributions are ALWAYS $10k/month; bottom-buying spends an internal
      reserve, never extra external cash
  cash-drag fix (from docs/reproduction.md):
    - reserve is capped at 30% of portfolio value; overflow buys QQQ
  leverage vehicle (from docs/options.md):
    - either TQQQ or a 12-month ATM call sleeve (convex, hard-floored),
      rolled every 6 months, capped at 40% of portfolio value

Decision tree (monthly, 5-day smoothed signals, data through previous close):
  n_low >= 2 (bottom)   : contribution + ENTIRE reserve -> leverage sleeve
  n_low == 1 (mild)     : contribution -> QQQ, deploy 1/3 of reserve -> QQQ
  n_low == 0:
    25d crash > 12%     : sell half the sleeve -> reserve; contribution -> QQQ
    CAPE>70% & near high: contribution -> reserve (cap 30%, overflow -> QQQ)
    overheated >= 6 mo  : sell 1/12 of sleeve -> reserve; contribution -> QQQ
    otherwise           : contribution -> QQQ; drip 1/6 of reserve -> QQQ
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import decision_days
from options import OptionPos, OptionsMarket
from strategies import Result

P = dict(cape_cheap=0.25, cape_rich=0.70, cape_bubble=0.85, dd_deep=-0.20,
         crash=-0.12, vix_panic=40.0, vix_calm=12.0, near_high=0.95,
         reserve_cap=0.30, sleeve_cap=0.40, drip=1 / 6, mild_deploy=1 / 3,
         trim=1 / 12, streak_min=6, roll_m=6, tenor_m=12, monthly=10_000.0)

WIN_2Y = 504  # trading days


def add_rolling_signals(df: pd.DataFrame, smooth: int = 5) -> pd.DataFrame:
    """dd/near-high vs the rolling 2-year high (shifted 1 day, like data.py)."""
    ndx5 = df["ndx"].rolling(smooth).mean()
    hi2y = ndx5.rolling(WIN_2Y, min_periods=60).max()
    out = df.copy()
    out["dd2y"] = (ndx5 / hi2y - 1.0).shift(1)
    out["near_hi2y"] = (ndx5 / hi2y >= P["near_high"]).shift(1).astype(float)
    return out


def dynamic_convexity(df: pd.DataFrame, mkt: OptionsMarket, start: str, end: str,
                      sleeve: str = "calls", monthly: float | None = None,
                      initial: float = 0.0, k_months: int | None = None,
                      last_extra: float = 0.0) -> Result:
    """sleeve: 'calls' (12M ATM, rolled 6M) or 'tqqq'.

    monthly: per-month contribution (default P['monthly']); initial: extra
    lump contributed in the first month (used by the site's reference simulator).
    k_months: if set, monthly contributions last only the first k_months
    decision days (contribution = 0 afterwards, strategy keeps running);
    last_extra is added to the contribution on decision day k_months - 1.
    Scope note: this engine tracks the strategy portfolio (QQQ + sleeve +
    reserve) only. The site's off-strategy cash pool (un-invested budget
    earning t-bills) is implemented in site/sim.js alone; parity tests
    align the strategy-portfolio path and check the pool separately.
    """
    days = decision_days(df, start, end)
    dayset = set(days)
    day_index = {d: i for i, d in enumerate(days)}
    idx = df.index[(df.index >= days[0]) & (df.index <= pd.Timestamp(end))]

    q_sh = 0.0
    t_sh = 0.0                      # tqqq sleeve
    calls: list[OptionPos] = []     # call sleeve
    reserve = 0.0
    streak = 0
    flows, values, events = [], pd.Series(0.0, index=idx), []

    def sleeve_val(d) -> float:
        return t_sh * float(df.at[d, "tqqq"]) + mkt.mtm(d, calls)

    def sleeve_sell(d, frac: float) -> float:
        """Sell `frac` of the sleeve at bid, return proceeds."""
        nonlocal t_sh, calls
        got = 0.0
        if t_sh > 0:
            got += t_sh * frac * float(df.at[d, "tqqq"])
            t_sh *= 1 - frac
        for p in calls:
            got += p.n * frac * mkt.trade_price(d, p.kind, p.K, p.expiry, "sell")
            p.n *= 1 - frac
        return got

    def sleeve_buy(d, i, dollars: float) -> None:
        nonlocal t_sh
        if dollars <= 0:
            return
        if sleeve == "tqqq":
            t_sh += dollars / float(df.at[d, "tqqq"])
        else:
            j = min(i + P["tenor_m"], len(days) - 1)
            if j <= i:
                return
            K = float(mkt.spot.loc[d])
            prem = mkt.trade_price(d, "call", K, days[j], "buy")
            calls.append(OptionPos("call", K, days[j], dollars / prem))

    for d in idx:
        reserve *= (1.0 + float(df.at[d, "tbill"])) ** (1 / 252)
        qqq_px = float(df.at[d, "qqq"])

        if d in dayset:
            i = day_index[d]
            # settle expired calls into reserve
            live = []
            for p in calls:
                if d >= p.expiry:
                    reserve += p.n * mkt.settle(p.expiry, p)
                else:
                    live.append(p)
            calls = live

            row = df.loc[d]
            n_low = int(row["cape_pct"] < P["cape_cheap"]) + \
                    int(row["dd2y"] < P["dd_deep"]) + \
                    int(row["vix5"] > P["vix_panic"])
            overheated = (row["cape_pct"] > P["cape_bubble"]) or (row["vix5"] < P["vix_calm"])
            streak = streak + 1 if (n_low == 0 and overheated) else 0
            expensive = (row["cape_pct"] > P["cape_rich"]) and row["near_hi2y"] > 0
            crash = row["crash25"] < P["crash"]
            base = P["monthly"] if monthly is None else monthly
            m = (base if (k_months is None or i < k_months) else 0.0) \
                + (initial if i == 0 else 0.0) \
                + (last_extra if (k_months is not None and i == k_months - 1) else 0.0)
            flows.append((d, -m))

            if n_low >= 2:
                action = f"BOTTOM deploy {m + reserve:,.0f} -> sleeve"
                sleeve_buy(d, i, m + reserve)
                reserve = 0.0
            elif n_low == 1:
                dep = reserve * P["mild_deploy"]
                action = f"MILD buy QQQ {m:,.0f} +deploy {dep:,.0f}"
                q_sh += (m + dep) / qqq_px
                reserve -= dep
            elif crash:
                got = sleeve_sell(d, 0.5)
                action = f"CRASH sell half sleeve {got:,.0f} -> reserve"
                reserve += got
                q_sh += m / qqq_px
            elif expensive:
                action = "EXPENSIVE cash -> reserve"
                reserve += m
            elif streak >= P["streak_min"]:
                got = sleeve_sell(d, P["trim"])
                action = f"OVERHEAT trim sleeve {got:,.0f} -> reserve"
                reserve += got
                q_sh += m / qqq_px
            else:
                drip = reserve * P["drip"]
                action = f"NORMAL buy QQQ {m:,.0f} +drip {drip:,.0f}"
                q_sh += (m + drip) / qqq_px
                reserve -= drip

            # maintenance: roll calls every roll_m months, enforce caps
            V = q_sh * qqq_px + reserve + sleeve_val(d)
            if sleeve == "calls" and i % P["roll_m"] == 0 and calls:
                pool = sleeve_sell(d, 1.0)
                calls = []
                sv_cap = P["sleeve_cap"] * V
                if pool > sv_cap:
                    q_sh += (pool - sv_cap) / qqq_px
                    pool = sv_cap
                sleeve_buy(d, i, pool)
            elif sleeve == "tqqq" and i % P["roll_m"] == 0:
                sv = sleeve_val(d)
                if sv > P["sleeve_cap"] * V:
                    q_sh += sleeve_sell(d, (sv - P["sleeve_cap"] * V) / sv) / qqq_px
            if reserve > P["reserve_cap"] * V:
                q_sh += (reserve - P["reserve_cap"] * V) / qqq_px
                reserve = P["reserve_cap"] * V

            events.append({"date": d, "action": action.split()[0], "detail": action,
                           "n_low": n_low, "cape_pct": float(row["cape_pct"]),
                           "dd2y": float(row["dd2y"]), "vix5": float(row["vix5"]),
                           "value_qqq": q_sh * qqq_px, "value_sleeve": sleeve_val(d),
                           "reserve": reserve})

        values.loc[d] = q_sh * qqq_px + reserve + sleeve_val(d)

    label = "动态凸性 (Call袖)" if sleeve == "calls" else "动态凸性 (TQQQ袖)"
    return Result(label, start, values, flows,
                  events=pd.DataFrame(events).set_index("date"))


def main() -> None:
    from data import build_master
    from strategies import dca
    from opt_strategies import defended_leverage

    STARTS = ["2000-01-01", "2005-01-01", "2010-01-01", "2015-01-01", "2020-01-01"]
    END = "2026-06-30"

    df, _ = build_master(end=END, cape_window_months=360)
    df = add_rolling_signals(df)
    mkt = OptionsMarket(df)

    rows = []
    for start in STARTS:
        runs = [
            dca(df, "qqq", start, END),
            dca(df, "tqqq", start, END),
            defended_leverage(df, mkt, start, END, call_frac=0.30),
            dynamic_convexity(df, mkt, start, END, sleeve="tqqq"),
            dynamic_convexity(df, mkt, start, END, sleeve="calls"),
        ]
        for r in runs:
            m = r.metrics()
            m["calmar"] = m["irr_pct"] / abs(m["mdd_pct"])
            rows.append(m)
            print(f"{start[:4]} {m['strategy']:<22}: IRR {m['irr_pct']:6.2f}%  "
                  f"MDD {m['mdd_pct']:7.2f}%  mult {m['multiple']:6.2f}x  calmar {m['calmar']:.2f}")

    out = pd.DataFrame(rows)
    out.to_csv(Path(__file__).resolve().parent.parent / "results" / "combined_summary.csv", index=False)
    print("\n=== five-start averages ===")
    print(out.groupby("strategy")[["irr_pct", "mdd_pct", "multiple", "calmar"]]
          .mean().round(2).sort_values("calmar", ascending=False).to_string())


if __name__ == "__main__":
    main()

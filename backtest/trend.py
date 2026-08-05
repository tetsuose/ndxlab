"""Faber 10-month SMA trend filter on top of the reference 75/25 constant mix.

Question (research-log 第八轮): does adding the classic trend rule improve
drawdown, and at what cost vs simply lowering the constant equity weight?

Rule (Faber 2007, "A Quantitative Approach to Tactical Asset Allocation"):
on each monthly decision day (first trading day), compare the last month-end
QQQ adj close vs the mean of the last 10 month-end closes — data through the
previous close only, consistent with the repo's no-lookahead convention.
Above -> rebalance to the risk-on weight; below -> to the risk-off weight.
Everything else is identical to strategies.constant_mix. With fewer than 10
month-ends of history the month defaults to risk-on.
"""

from __future__ import annotations

import pandas as pd

from data import decision_days
from strategies import Result


def month_end_closes(df: pd.DataFrame) -> pd.Series:
    """QQQ adj close on the last trading day of each month."""
    px = df["qqq"]
    g = px.groupby([px.index.year, px.index.month])
    idx = pd.DatetimeIndex(g.apply(lambda s: s.index[-1]).values)
    return pd.Series(g.last().values, index=idx).sort_index()


def _risk_on(me: pd.Series, d: pd.Timestamp, n: int) -> bool:
    past = me[me.index < d]
    if len(past) < n:
        return True
    window = past.iloc[-n:]
    return bool(window.iloc[-1] > window.mean())


def trend_mix(df: pd.DataFrame, start: str, end: str, w_on: float = 0.75,
              w_off: float = 0.0, n: int = 10, budget: float = 100_000.0,
              name: str | None = None) -> Result:
    """constant_mix with a monthly 10M-SMA switch between two target weights."""
    me = month_end_closes(df)
    days = decision_days(df, start, end)
    dayset = set(days)
    idx = df.index[(df.index >= days[0]) & (df.index <= pd.Timestamp(end))]

    on = _risk_on(me, days[0], n)
    w = w_on if on else w_off
    q_sh = w * budget / float(df.at[days[0], "qqq"])
    cash = (1 - w) * budget
    values = pd.Series(0.0, index=idx)
    switches, off_months, months = 0, int(not on), 1
    for d in idx:
        if d != days[0]:
            cash *= (1.0 + float(df.at[d, "tbill"])) ** (1 / 252)
        px = float(df.at[d, "qqq"])
        v = q_sh * px + cash
        if d in dayset and d != days[0]:
            now = _risk_on(me, d, n)
            switches += now != on
            off_months += not now
            months += 1
            on = now
            w = w_on if on else w_off
            q_sh = w * v / px
            cash = (1 - w) * v
        values.loc[d] = v
    r = Result(name or f"trend {int(round(w_on * 100))}->{int(round(w_off * 100))}",
               start, values, [(days[0], -budget)])
    r.diag = {"switches": switches, "off_months": off_months, "months": months}
    return r


def episodes(df: pd.DataFrame, start: str, end: str, n: int = 10) -> pd.DataFrame:
    """Every risk-off episode: exit vs re-entry price. Negative px change =
    the filter saved money; positive = whipsaw (bought back higher)."""
    me = month_end_closes(df)
    px = df["qqq"]
    rows = []
    state, exit_d = True, None
    for d in decision_days(df, start, end):
        on = _risk_on(me, d, n)
        if state and not on:
            state, exit_d = False, d
        elif not state and on:
            state = True
            chg = float(px.loc[d]) / float(px.loc[exit_d]) - 1.0
            rows.append({"exit": exit_d.date(), "reentry": d.date(),
                         "px_change_pct": round(chg * 100, 1)})
    if not state:
        rows.append({"exit": exit_d.date(), "reentry": None, "px_change_pct": None})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from data import build_master
    from strategies import constant_mix

    END = "2026-06-30"
    df, _ = build_master(end=END)

    rows = []
    for start in ["2000-01-01", "2005-01-01", "2010-01-01", "2015-01-01", "2020-01-01"]:
        runs = [
            constant_mix(df, start, END, w=0.75, name="CM 75/25 (reference)"),
            trend_mix(df, start, END, 0.75, 0.0, name="75/25+10M-MA off->cash"),
            trend_mix(df, start, END, 0.75, 0.375, name="75/25+10M-MA off->37.5"),
            constant_mix(df, start, END, w=0.60, name="CM 60/40"),
            constant_mix(df, start, END, w=1.00, name="QQQ 100"),
            trend_mix(df, start, END, 1.0, 0.0, name="Faber 100/0 (classic)"),
        ]
        for r in runs:
            m = r.metrics()
            rows.append({"start": start[:4], "strategy": m["strategy"],
                         "irr_pct": round(m["irr_pct"], 2),
                         "mdd_pct": round(m["mdd_pct"], 1),
                         "terminal_M": round(m["terminal"] / 1e6, 2),
                         **{k: r.diag.get(k, "") for k in ("switches", "off_months")}})
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    for s, g in out.groupby("start", sort=True):
        print(f"\n=== start {s} -> {END} (hypothetical lump-sum $100k) ===")
        print(g.drop(columns="start").to_string(index=False))

    ep = episodes(df, "2000-01-01", END)
    print("\n=== 10M-MA risk-off episodes since 2000 ===")
    print(ep.to_string(index=False))
    done = ep.dropna(subset=["px_change_pct"])
    saved, whip = done[done.px_change_pct < 0], done[done.px_change_pct > 0]
    print(f"\nepisodes: {len(ep)} | saved: {len(saved)} (avg {saved.px_change_pct.mean():.1f}%)"
          f" | whipsaw: {len(whip)} (avg +{whip.px_change_pct.mean():.1f}%)")

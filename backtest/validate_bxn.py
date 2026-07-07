"""Validate the synthetic options engine against the real CBOE BXN index.

BXN = hold the Nasdaq-100 (total return) and sell one near-ATM one-month call
each month, premiums reinvested. We replicate that with our model prices
(underlying proxy: QQQ total return) over BXN's public history (2009-09..now)
and compare annualized returns and monthly-return correlation.

If the synthetic tracks the real index closely, model option prices are
realistic enough for strategy comparisons.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import build_master, decision_days
from options import OptionPos, OptionsMarket

DATA = Path(__file__).resolve().parent.parent / "data"


def replicate_buywrite(df: pd.DataFrame, mkt: OptionsMarket, start: str, end: str,
                       otm: float = 0.005) -> pd.Series:
    days = decision_days(df, start, end)
    dayset = set(days)
    day_index = {d: i for i, d in enumerate(days)}
    idx = df.index[(df.index >= days[0]) & (df.index <= pd.Timestamp(end))]

    px = df["qqq"]
    shares = 100.0 / float(px.loc[idx[0]])
    cash = 0.0
    positions: list[OptionPos] = []
    values = pd.Series(0.0, index=idx)

    for d in idx:
        cash *= (1.0 + float(df.at[d, "tbill"])) ** (1 / 252)
        if d in dayset:
            for p in positions:
                cash += p.n * mkt.settle(p.expiry, p)
            positions = []
            if cash > 0:  # reinvest premiums/settlements
                shares += cash / float(px.loc[d])
                cash = 0.0
            elif cash < 0:  # settlement exceeded reserves: fund from shares
                shares += cash / float(px.loc[d])
                cash = 0.0
            i = day_index[d]
            if i + 1 < len(days):
                K = float(mkt.spot.loc[d]) * (1 + otm)
                prem = mkt.trade_price(d, "call", K, days[i + 1], "sell")
                cash += shares * prem
                positions = [OptionPos("call", K, days[i + 1], -shares)]
        values.loc[d] = shares * float(px.loc[d]) + cash + mkt.mtm(d, positions)
    return values


def main() -> None:
    df, _ = build_master(end="2026-06-30")
    mkt = OptionsMarket(df)

    bxn = pd.read_csv(DATA / "bxn_cboe.csv", parse_dates=["DATE"], index_col="DATE")["BXN"]
    start, end = "2009-10-01", "2026-06-30"
    syn = replicate_buywrite(df, mkt, start, end)

    both = pd.concat([syn.rename("syn"), bxn.rename("bxn")], axis=1).dropna()
    both = both / both.iloc[0] * 100.0
    yrs = (both.index[-1] - both.index[0]).days / 365.25
    cagr = lambda s: (s.iloc[-1] / s.iloc[0]) ** (1 / yrs) - 1  # noqa: E731
    r_m = both.resample("ME").last().pct_change().dropna()

    print(f"period: {both.index[0].date()} .. {both.index[-1].date()} ({yrs:.1f}y)")
    print(f"CAGR   synthetic: {cagr(both['syn']) * 100:6.2f}%")
    print(f"CAGR   real BXN : {cagr(both['bxn']) * 100:6.2f}%")
    print(f"monthly-return corr: {r_m['syn'].corr(r_m['bxn']):.4f}")
    print(f"terminal ratio syn/real: {both['syn'].iloc[-1] / both['bxn'].iloc[-1]:.3f}")
    te = (r_m["syn"] - r_m["bxn"]).std() * (12 ** 0.5) * 100
    print(f"annualized tracking error: {te:.2f}%")

    # QQQ buy-and-hold same window, for context
    qqq = df["qqq"].reindex(both.index).ffill()
    print(f"CAGR   QQQ B&H  : {((qqq.iloc[-1]/qqq.iloc[0])**(1/yrs)-1)*100:6.2f}%")


if __name__ == "__main__":
    main()

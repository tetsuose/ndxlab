"""Scenario pricing: USO if a quoted WTI contract reaches a target price.

The quoted contract (default: the exchange front month, which is what most
"WTI 主连" series show until a few sessions before expiry) moves linearly from
the anchor settlement to the target by the hit date.  Adjacent CL months are
priced off it with one relative spread s (month m+1 = month m / (1 + s)),
which also moves linearly from today's value to an assumed value.  USO's NAV
is then rolled forward session by session with the official roll calendar,
so roll gains or losses land on the actual roll days.

    .venv/bin/python backtest/uso_scenario.py --target 80 --until 2026-10-09
"""

from __future__ import annotations

import argparse

import pandas as pd

from uso_model import (
    DEFAULT_NET_CARRY,
    Anchor,
    Contract,
    RollWindow,
    anchor_from_uscf,
    front_contract,
    holdings_after,
    load_roll_windows,
    roll_anchor,
    sessions_between,
)

# Front/second-month relative spread when the front month traded near $80
# (2026-07-22..09-22, 15 sessions with the front in $77-84): median 1.7%,
# range 1.0%-3.5%; a linear fit on all 44 sessions gives 1.8% at $80.
DEFAULT_SPREADS = (0.010, 0.018, 0.035)


def _month_index(contract: Contract) -> int:
    return contract.year * 12 + contract.month


def curve_prices(quoted: Contract, price: float, spread: float, months) -> dict[Contract, float]:
    """Prices of ``months`` implied by the quoted month and a relative spread."""
    return {c: price * (1.0 + spread) ** (_month_index(quoted) - _month_index(c)) for c in months}


def scenario_nav(
    anchor: Anchor,
    windows: list[RollWindow],
    quoted: Contract,
    target: float,
    hit: str | pd.Timestamp,
    spread_start: float,
    spread_end: float,
    net_carry: float = DEFAULT_NET_CARRY,
) -> float:
    """USO NAV per share at the settlement of ``hit`` along the linear path."""
    held = max(anchor.weights, key=anchor.weights.get)
    start = curve_prices(held, anchor.settles[held], spread_start, [quoted])[quoted]
    sessions = sessions_between(anchor.session + pd.Timedelta(days=1), hit)
    if not len(sessions):
        raise ValueError(f"no sessions between {anchor.session:%Y-%m-%d} and {hit}")
    state = anchor
    for step, day in enumerate(sessions, start=1):
        fraction = step / len(sessions)
        price = start + (target - start) * fraction
        spread = spread_start + (spread_end - spread_start) * fraction
        months = set(state.weights) | set(holdings_after(day, windows))
        state = roll_anchor(state, day, curve_prices(quoted, price, spread, months), windows, net_carry)
    return state.nav


def scenario_table(
    anchor: Anchor,
    windows: list[RollWindow],
    quoted: Contract | None,
    target: float,
    until: str | pd.Timestamp,
    spread_start: float,
    spreads=DEFAULT_SPREADS,
    net_carry: float = DEFAULT_NET_CARRY,
) -> pd.DataFrame:
    """USO NAV for every possible hit session up to ``until`` and each end spread."""
    rows = []
    for hit in sessions_between(anchor.session + pd.Timedelta(days=1), until):
        contract = quoted or front_contract(hit)
        row = {"hit": hit.date(), "quoted": contract.code,
               "uso_holds_after": " ".join(f"{c.code}:{w:.0%}" for c, w in holdings_after(hit, windows).items())}
        for spread in spreads:
            row[f"spread_{spread:.1%}"] = scenario_nav(
                anchor, windows, contract, target, hit, spread_start, spread, net_carry
            )
        rows.append(row)
    return pd.DataFrame(rows).set_index("hit")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--target", type=float, required=True, help="price of the quoted contract, e.g. 80")
    parser.add_argument("--until", required=True, help="last possible hit date, e.g. 2026-10-09")
    parser.add_argument("--quoted", action="append", default=None,
                        help="quoted contract(s), e.g. CLX26 CLZ26; default: exchange front month")
    parser.add_argument("--spreads", type=float, nargs="+", default=list(DEFAULT_SPREADS))
    parser.add_argument("--net-carry", type=float, default=DEFAULT_NET_CARRY)
    args = parser.parse_args()

    import yfinance as yf

    from fetch_uso_data import fetch_uscf_anchor_inputs

    anchor, _ = anchor_from_uscf(*fetch_uscf_anchor_inputs(save=False))
    held = max(anchor.weights, key=anchor.weights.get)
    near, far = (yf.Ticker(c.yahoo).history(period="1d", interval="1m")["Close"].iloc[-1]
                 for c in (held, held.shift(1)))
    spread_start = near / far - 1.0
    windows = load_roll_windows()
    print(f"Anchor {anchor.session:%Y-%m-%d}: NAV {anchor.nav:.4f}, {held} settle {anchor.settles[held]:.2f}; "
          f"live {held}/{held.shift(1)} spread {spread_start:.2%}")
    quoted_list = [Contract.parse(q, anchor.session) for q in args.quoted] if args.quoted else [None]
    for quoted in quoted_list:
        table = scenario_table(anchor, windows, quoted, args.target, args.until, spread_start,
                               args.spreads, args.net_carry)
        label = quoted.code if quoted else "exchange front month"
        print(f"\nUSO NAV if {label} = {args.target:g} at the hit session (columns: spread at the hit)")
        print(table.round(2).to_string())
        values = table.filter(like="spread_")
        print(f"range {values.min().min():.2f} .. {values.max().max():.2f}")


if __name__ == "__main__":
    main()

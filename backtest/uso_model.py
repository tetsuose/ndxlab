"""USO fair-value model: map live WTI futures prices to a synchronous USO price.

What USO holds (10-K FY2025, verified against the official NAV history):

* ~100% of NAV notional in the "Benchmark Oil Futures Contract": the NYMEX WTI
  (CL) month that expires next.  Part of the exposure sits in OTC total-return
  swaps (Macquarie MQCP361E, SocGen SGIXCWTI) that reference the same
  benchmark because USO's position exceeds NYMEX accountability levels.
* The cash side (T-bills, money funds, cash) earns the collateral yield; the
  fund pays ~0.45% management fee plus ~0.4% other expenses a year.
* The official NAV marks NYMEX futures at the 2:30 p.m. ET settlement.
* Roll: from the near month (expiring this month) into the next month over
  the window USCF publishes each year.  2026+: first 5 trading days of every
  month, 20% per day.  May 2020-2025: ~10 trading days from the first
  trading day.  Before 2020: 4 trading days starting two weeks before the
  near month's last trade date.

Synchronous fair value at time t of session d (before that day's settlement):

    NAV*(t) = NAV(d-1) * [1 + sum_c w_c * (F_c(t) / S_c(d-1) - 1) + carry]

w_c are the post-settlement holdings of session d-1 (they sum to 1), S_c the
settlement prices already embedded in NAV(d-1), F_c(t) live futures prices,
and carry = (collateral yield - expenses) * calendar days / 365.  After 2:30
p.m. the anchor moves to today's settlement (and today's roll trades).

CLI (prints the fair value using USCF's latest official NAV and holdings):

    .venv/bin/python backtest/uso_model.py                 # live Yahoo futures
    .venv/bin/python backtest/uso_model.py --price 89.62   # a price you know
    .venv/bin/python backtest/uso_model.py --price CLZ26=87.41
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Mapping

import exchange_calendars as xcals
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "uso"
ROLL_WINDOWS_CSV = DATA / "uso_roll_windows.csv"

MARKET_TZ = "America/New_York"
# NYMEX business days follow the U.S. equity holiday schedule closely enough
# for the CL last-trade rule (verified against EIA contract-1 rolls 2009-2024).
CALENDAR_NAME = "XNYS"
BARRELS_PER_CONTRACT = 1000
MONTH_CODES = "FGHJKMNQUVXZ"
MONTH_ABBR = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]

# Collateral yield minus total expenses (10-K 2025: 3.92% yield, 0.45% fee
# plus 0.41% other expenses).  Only used when no T-bill series is supplied.
DEFAULT_NET_CARRY = 0.030
DEFAULT_EXPENSE_RATIO = 0.0086

# Roll-rule eras when no official USCF window is available.
PRE2020_ROLL_DAYS = 4
PRE2020_ROLL_LEAD = pd.Timedelta(days=14)
FIVE_DAY_ROLL_START = pd.Timestamp("2026-01-01")
FIVE_DAY_ROLL_DAYS = 5


# ---------------------------------------------------------------- calendar


@lru_cache(maxsize=1)
def _sessions() -> pd.DatetimeIndex:
    end = pd.Timestamp.today().normalize() + pd.DateOffset(years=3)
    calendar = xcals.get_calendar(CALENDAR_NAME, start="2005-01-01", end=end)
    sessions = pd.DatetimeIndex(calendar.sessions)
    return sessions.tz_localize(None) if sessions.tz is not None else sessions


def _day(value: str | pd.Timestamp) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert(MARKET_TZ).tz_localize(None)
    return stamp.normalize()


def sessions_between(start: str | pd.Timestamp, end: str | pd.Timestamp) -> pd.DatetimeIndex:
    sessions = _sessions()
    return sessions[(sessions >= _day(start)) & (sessions <= _day(end))]


def cl_last_trade_date(year: int, month: int) -> pd.Timestamp:
    """NYMEX CL rule 200.25 for the contract delivering in (year, month).

    Trading ends three business days before the 25th calendar day of the prior
    month; if the 25th is not a business day, three business days before the
    last business day preceding the 25th.
    """
    prior = pd.Timestamp(year, month, 1) - pd.offsets.MonthBegin(1)
    sessions = _sessions()
    anchor = sessions.searchsorted(prior.replace(day=25), side="right") - 1
    return sessions[anchor - 3]


# --------------------------------------------------------------- contracts


@dataclass(frozen=True, order=True)
class Contract:
    """A NYMEX WTI light sweet crude (CL) futures contract by delivery month."""

    year: int
    month: int

    def __post_init__(self) -> None:
        if not 1 <= self.month <= 12:
            raise ValueError(f"invalid contract month {self.month}")

    @classmethod
    def parse(cls, text: str, reference: str | pd.Timestamp | None = None) -> "Contract":
        """Parse CLX26, CLX6, CLX26.NYM, X26, 2026-11 or 'WTI CRUDE FUTURE NOV26'."""
        raw = str(text).strip().upper()
        match = re.fullmatch(r"(\d{4})-?(\d{2})", raw)
        if match:
            return cls(int(match.group(1)), int(match.group(2)))
        match = re.search(r"\b(" + "|".join(MONTH_ABBR) + r")(\d{2})\b", raw)
        if match:
            return cls(2000 + int(match.group(2)), MONTH_ABBR.index(match.group(1)) + 1)
        match = re.fullmatch(r"(?:CL)?([FGHJKMNQUVXZ])(\d{1,2})(?:\.NYM)?", raw)
        if not match:
            raise ValueError(f"cannot parse CL contract from {text!r}")
        month = MONTH_CODES.index(match.group(1)) + 1
        digits = match.group(2)
        if len(digits) == 2:
            return cls(2000 + int(digits), month)
        # Single-digit year (USCF identifiers such as CLX6): nearest decade.
        ref_year = _day(reference or pd.Timestamp.today()).year
        year = ref_year - (ref_year - int(digits)) % 10
        if year < ref_year - 2:
            year += 10
        return cls(year, month)

    @property
    def code(self) -> str:
        return f"CL{MONTH_CODES[self.month - 1]}{self.year % 100:02d}"

    @property
    def yahoo(self) -> str:
        return f"{self.code}.NYM"

    def shift(self, months: int) -> "Contract":
        index = self.year * 12 + (self.month - 1) + months
        return Contract(index // 12, index % 12 + 1)

    def last_trade_date(self) -> pd.Timestamp:
        return cl_last_trade_date(self.year, self.month)

    def __str__(self) -> str:
        return self.code


def front_contract(value: str | pd.Timestamp) -> Contract:
    """Nearest CL contract still trading on ``value`` (the exchange's month 1)."""
    day = _day(value)
    contract = Contract(day.year, day.month).shift(1)
    while contract.shift(-1).last_trade_date() >= day:
        contract = contract.shift(-1)
    while contract.last_trade_date() < day:
        contract = contract.shift(1)
    return contract


# ------------------------------------------------------------ roll windows


@dataclass(frozen=True)
class RollWindow:
    """USO moves ``first`` into ``second`` in equal steps over the sessions."""

    begin: pd.Timestamp
    end: pd.Timestamp
    first: Contract
    second: Contract
    source: str = "official"

    @property
    def sessions(self) -> pd.DatetimeIndex:
        return sessions_between(self.begin, self.end)


def _window_for_month(begin: pd.Timestamp, end: pd.Timestamp, source: str) -> RollWindow:
    # The near month expires in the roll's calendar month (delivery month + 1).
    first = Contract(begin.year, begin.month).shift(1)
    if first.last_trade_date() <= end:
        raise ValueError(f"roll {begin:%Y-%m-%d}..{end:%Y-%m-%d} ends after {first} expires")
    return RollWindow(begin, end, first, first.shift(1), source)


def parse_uscf_roll_csv(text: str) -> list[RollWindow]:
    """USO rows of a USCF 'Roll/Rebalance Dates' CSV (format varies by year)."""
    windows = []
    for line in text.replace("\r", "\n").split("\n"):
        fields = [field.strip() for field in line.split(",")]
        if len(fields) < 3 or fields[0] != "USO" or not fields[1] or not fields[2]:
            continue
        begin = pd.to_datetime(fields[1], format="%d-%b-%y")
        end = pd.to_datetime(fields[2], format="%d-%b-%y")
        windows.append(_window_for_month(begin, end, "official"))
    return windows


def pre2020_roll_windows(start: str, end: str) -> list[RollWindow]:
    """4-session roll starting two weeks before the near month's last trade date.

    USCF only publishes roll calendars from 2020.  The Jan-Apr 2020 official
    windows all start 14 calendar days before expiry; a 12-18 day sweep on
    2009-2019 NAV data selects the same 14-day lead.
    """
    windows = []
    sessions = _sessions()
    month = pd.Timestamp(start).to_period("M")
    while month <= pd.Timestamp(end).to_period("M"):
        first = Contract(month.year, month.month).shift(1)
        begin_index = sessions.searchsorted(first.last_trade_date() - PRE2020_ROLL_LEAD)
        days = sessions[begin_index : begin_index + PRE2020_ROLL_DAYS]
        windows.append(RollWindow(days[0], days[-1], first, first.shift(1), "rule:pre2020"))
        month += 1
    return windows


def five_day_roll_windows(start: str, end: str) -> list[RollWindow]:
    """2026+ prospectus rule: the first five trading days of each month."""
    windows = []
    month = pd.Timestamp(start).to_period("M")
    while month <= pd.Timestamp(end).to_period("M"):
        days = sessions_between(month.start_time, month.end_time)[:FIVE_DAY_ROLL_DAYS]
        windows.append(_window_for_month(days[0], days[-1], "rule:5day"))
        month += 1
    return windows


def load_roll_windows(path: Path = ROLL_WINDOWS_CSV, horizon_months: int = 6) -> list[RollWindow]:
    """Official USCF windows (2020+) with rule-based windows before and after."""
    official: list[RollWindow] = []
    if path.exists():
        table = pd.read_csv(path, parse_dates=["begin", "end"])
        official = [_window_for_month(row.begin, row.end, "official") for row in table.itertuples()]
    first_official = min((w.begin for w in official), default=FIVE_DAY_ROLL_START)
    last_official = max((w.begin for w in official), default=FIVE_DAY_ROLL_START - pd.Timedelta(days=1))
    windows = [w for w in pre2020_roll_windows("2006-05-01", "2019-12-31") if w.begin < first_official]
    windows += official
    future_start = max(last_official + pd.offsets.MonthBegin(1), FIVE_DAY_ROLL_START)
    future_end = pd.Timestamp.today().normalize() + pd.DateOffset(months=horizon_months)
    windows += five_day_roll_windows(str(future_start.date()), str(future_end.date()))
    return sorted(windows, key=lambda w: w.begin)


def holdings_after(value: str | pd.Timestamp, windows: Iterable[RollWindow]) -> dict[Contract, float]:
    """Benchmark weights held after ``value``'s settlement-time roll trades."""
    day = _day(value)
    current = None
    for window in windows:
        if window.begin > day:
            break
        current = window
    if current is None:
        raise ValueError(f"no roll window on or before {day:%Y-%m-%d}")
    if day > current.end:
        return {current.second: 1.0}
    sessions = current.sessions
    done = int((sessions <= day).sum())
    moved = done / len(sessions)
    weights = {current.first: 1.0 - moved, current.second: moved}
    return {contract: weight for contract, weight in weights.items() if weight > 1e-12}


# -------------------------------------------------------------- fair value


@dataclass(frozen=True)
class Anchor:
    """Official state after one session's 2:30 p.m. settlement."""

    session: pd.Timestamp
    nav: float
    settles: Mapping[Contract, float]
    weights: Mapping[Contract, float]

    def multiplier(self, contract: Contract | None = None) -> float:
        """USO dollars per $1 of the contract price (USO ~= multiplier * F)."""
        contract = contract or max(self.weights, key=self.weights.get)
        return self.nav / self.settles[contract]


def fill_prices(anchor: Anchor, prices: Mapping[Contract, float]) -> dict[Contract, float]:
    """Complete missing held-contract prices from any known WTI month.

    A missing month is assumed to move by the same percentage since the anchor
    settlement as the first known month.  This is the "I only know one WTI
    price" approximation; its error is measured in docs/uso.md.
    """
    filled = dict(prices)
    known = [c for c in prices if c in anchor.settles]
    for contract in anchor.weights:
        if contract in filled:
            continue
        if not known:
            raise ValueError(f"no price for {contract} and no other anchored WTI month")
        ref = known[0]
        filled[contract] = anchor.settles[contract] * prices[ref] / anchor.settles[ref]
    return filled


def fair_value(
    anchor: Anchor,
    prices: Mapping[Contract, float],
    on: str | pd.Timestamp | None = None,
    net_carry: float = DEFAULT_NET_CARRY,
) -> float:
    """USO NAV implied by live futures prices (per share)."""
    prices = fill_prices(anchor, prices)
    move = sum(w * (prices[c] / anchor.settles[c] - 1.0) for c, w in anchor.weights.items())
    days = 0 if on is None else max((_day(on) - anchor.session).days, 0)
    return anchor.nav * (1.0 + move + net_carry * days / 365.0)


def roll_anchor(
    anchor: Anchor,
    session: str | pd.Timestamp,
    settles: Mapping[Contract, float],
    windows: Iterable[RollWindow],
    net_carry: float = DEFAULT_NET_CARRY,
) -> Anchor:
    """Carry the anchor through ``session``'s settlement (model NAV + new holdings)."""
    day = _day(session)
    nav = fair_value(anchor, settles, on=day, net_carry=net_carry)
    weights = holdings_after(day, windows)
    merged = {**anchor.settles, **settles}
    missing = [c for c in weights if c not in merged]
    if missing:
        raise ValueError(f"settlement missing for {missing} on {day:%Y-%m-%d}")
    return Anchor(day, nav, merged, weights)


def anchor_from_uscf(holdings: list[dict], dailyprice: dict) -> tuple[Anchor, dict]:
    """Build the anchor from USCF's daily holdings file and NAV record.

    Futures weights come from contract counts at settlement.  The OTC swaps
    reference the same benchmark, so exposure is normalised to 100% of NAV:
    daily NAV returns in Jul-Sep 2026 show a beta of 1.000 to the held month,
    while the file's swap market values would imply ~102%.
    """
    session = _day(dailyprice["displaydate"])
    futures = [h for h in holdings if h.get("holdingtype") == "Futures" and h.get("possessionname") == "Hold"]
    if not futures:
        raise ValueError("holdings file has no futures rows")
    as_of = {_day(h["asofdate"]) for h in futures}
    if as_of != {session}:
        raise ValueError(f"holdings as of {sorted(as_of)} but NAV as of {session:%Y-%m-%d}")
    settles, notional = {}, {}
    for row in futures:
        contract = Contract.parse(row["name"])
        price = float(row.get("settlementprice") or row["contractprice"])
        settles[contract] = price
        notional[contract] = notional.get(contract, 0.0) + float(row["shares"]) * BARRELS_PER_CONTRACT * price
    total = sum(notional.values())
    nav_total = float(dailyprice["navtotal"])
    swaps = sum(float(h["marketvalue"]) for h in holdings if h.get("holdingtype") == "Swap")
    anchor = Anchor(
        session=session,
        nav=float(dailyprice.get("navextended") or dailyprice["nav"]),
        settles=settles,
        weights={c: v / total for c, v in notional.items()},
    )
    diagnostics = {
        "futures_share_of_nav": total / nav_total,
        "swap_share_of_nav": swaps / nav_total,
        "shares_outstanding": float(dailyprice["so"]),
        "nav_total": nav_total,
        "market_close": dailyprice.get("marketvalue"),
    }
    return anchor, diagnostics


# --------------------------------------------------------------------- CLI


def _parse_price_args(values: list[str], anchor: Anchor) -> dict[Contract, float]:
    prices: dict[Contract, float] = {}
    for value in values:
        if "=" in value:
            name, number = value.split("=", 1)
            prices[Contract.parse(name, anchor.session)] = float(number)
        else:
            held = max(anchor.weights, key=anchor.weights.get)
            prices[held] = float(value)
    return prices


def _yahoo_last(contract: Contract) -> tuple[float, pd.Timestamp] | None:
    import yfinance as yf

    bars = yf.Ticker(contract.yahoo).history(period="1d", interval="1m")
    return (float(bars["Close"].iloc[-1]), bars.index[-1]) if len(bars) else None


def _yahoo_settle(contract: Contract, session: pd.Timestamp) -> float:
    import yfinance as yf

    bars = yf.Ticker(contract.yahoo).history(start=str(session.date()),
                                             end=str((session + pd.Timedelta(days=1)).date()), interval="1d")
    if not len(bars):
        raise ValueError(f"no Yahoo settlement for {contract} on {session:%Y-%m-%d}")
    return float(bars["Close"].iloc[-1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--price", action="append", default=[], help="CL price, e.g. 89.62 or CLZ26=87.41")
    parser.add_argument("--net-carry", type=float, default=DEFAULT_NET_CARRY)
    args = parser.parse_args()

    from fetch_uso_data import fetch_uscf_anchor_inputs

    anchor, info = anchor_from_uscf(*fetch_uscf_anchor_inputs(save=False))
    now = pd.Timestamp.now(tz=MARKET_TZ)
    print(f"Official anchor {anchor.session:%Y-%m-%d}: NAV {anchor.nav:.4f}  "
          f"(futures {info['futures_share_of_nav']:.1%} + swaps {info['swap_share_of_nav']:.1%} of NAV)")
    for contract, weight in anchor.weights.items():
        print(f"  {contract}: weight {weight:.0%}, settle {anchor.settles[contract]:.2f}, "
              f"USO = {anchor.nav / anchor.settles[contract]:.5f} x {contract}")
    today = _day(now)
    if today in _sessions() and today > anchor.session:
        todays = holdings_after(today, load_roll_windows())
        if todays != dict(anchor.weights):
            print("  note: roll day - after today's 2:30 p.m. ET settlement USO holds "
                  + ", ".join(f"{c} {w:.0%}" for c, w in todays.items()))

    if args.price:
        prices = _parse_price_args(args.price, anchor)
        stamp = now
    else:
        live = {c: q for c in anchor.weights if (q := _yahoo_last(c))}
        prices = {c: p for c, (p, _) in live.items()}
        stamp = max(t for _, t in live.values())
        for contract, (price, when) in live.items():
            print(f"  live {contract}: {price:.2f} @ {when:%Y-%m-%d %H:%M %Z} (Yahoo, may be delayed)")
    extra = {c: _yahoo_settle(c, anchor.session) for c in prices if c not in anchor.settles}
    if extra:
        anchor = Anchor(anchor.session, anchor.nav, {**anchor.settles, **extra}, anchor.weights)
        for contract, settle in extra.items():
            print(f"  proxy {contract}: settle {settle:.2f} on {anchor.session:%Y-%m-%d}; "
                  f"held months assumed to move by the same percentage")
    value = fair_value(anchor, prices, on=stamp, net_carry=args.net_carry)
    shown = ", ".join(f"{c}={p:.2f}" for c, p in fill_prices(anchor, prices).items() if c in anchor.weights)
    print(f"USO fair value = {value:.2f}   (held-month prices used: {shown})")


if __name__ == "__main__":
    main()

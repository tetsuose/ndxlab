"""U.S. equity-calendar gate for the production data refresh.

The live model freezes its 200-day QQQ trend state at the final close of each
completed month.  The workflow runs once, just after midnight Eastern on the
first calendar day of the next month.  This module resolves the prior month's
exact final exchange session and verifies that its close is ready.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import exchange_calendars as xcals
import pandas as pd

# exchange_calendars maps its XNAS alias to the shared U.S. equity-session
# calendar used by Nasdaq securities such as QQQ.
CALENDAR_NAME = "XNAS"
MARKET_TIMEZONE = "America/New_York"
DEFAULT_SETTLEMENT_DELAY = pd.Timedelta(hours=2)


def _as_date(value: str | pd.Timestamp) -> pd.Timestamp:
    """Return a timezone-naive, normalized session label."""
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_localize(None)
    return stamp.normalize()


def _calendar(start: pd.Timestamp, end: pd.Timestamp):
    return xcals.get_calendar(CALENDAR_NAME, start=start, end=end)


def last_trading_day(value: str | pd.Timestamp) -> pd.Timestamp:
    """Last regular U.S. equity session in ``value``'s calendar month."""
    day = _as_date(value)
    month_start = day.replace(day=1)
    month_end = month_start + pd.offsets.MonthEnd(0)
    # The constructed calendar is already clipped to this range. Reading its
    # sessions directly also works when either calendar boundary is a weekend.
    sessions = _calendar(month_start, month_end).sessions
    if sessions.empty:
        raise ValueError(f"No {CALENDAR_NAME} sessions found for {day:%Y-%m}")
    return _as_date(sessions[-1])


def is_last_trading_day(value: str | pd.Timestamp) -> bool:
    day = _as_date(value)
    return day == last_trading_day(day)


def next_trading_day(value: str | pd.Timestamp) -> pd.Timestamp:
    """First regular U.S. equity session strictly after ``value``."""
    day = _as_date(value)
    start = day + pd.Timedelta(days=1)
    end = day + pd.Timedelta(days=31)
    sessions = _calendar(start, end).sessions
    if sessions.empty:
        raise ValueError(f"No {CALENDAR_NAME} session found after {day:%Y-%m-%d}")
    return _as_date(sessions[0])


@dataclass(frozen=True)
class RefreshDecision:
    should_refresh: bool
    market_date: pd.Timestamp
    target_session: pd.Timestamp
    market_close: pd.Timestamp
    eligible_at: pd.Timestamp
    reason: str


def refresh_decision(
    now: str | pd.Timestamp | None = None,
    settlement_delay: pd.Timedelta = DEFAULT_SETTLEMENT_DELAY,
) -> RefreshDecision:
    """Decide whether a scheduled refresh may run at ``now``.

    ``now`` is interpreted as UTC when passed without a timezone.  The delay
    gives daily data vendors time to publish the official close.  Exchange
    close times come from the calendar, so early-close sessions are handled.
    """
    current = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if current.tzinfo is None:
        current = current.tz_localize("UTC")
    else:
        current = current.tz_convert("UTC")

    market_date = _as_date(current.tz_convert(MARKET_TIMEZONE))
    completed_month = market_date.replace(day=1) - pd.Timedelta(days=1)
    target_session = last_trading_day(completed_month)
    cal = _calendar(
        target_session - pd.Timedelta(days=1),
        target_session + pd.Timedelta(days=1),
    )
    market_close = pd.Timestamp(cal.session_close(target_session)).tz_convert("UTC")
    eligible_at = market_close + settlement_delay

    if market_date.day != 1:
        reason = f"{market_date:%Y-%m-%d} is not the first calendar day of a month"
        should_refresh = False
    elif current < eligible_at:
        reason = f"month-end close is still settling until {eligible_at.isoformat()}"
        should_refresh = False
    else:
        reason = f"final monthly session {target_session:%Y-%m-%d} has settled"
        should_refresh = True

    return RefreshDecision(
        should_refresh=should_refresh,
        market_date=market_date,
        target_session=target_session,
        market_close=market_close,
        eligible_at=eligible_at,
        reason=reason,
    )


def _write_github_output(path: Path, values: dict[str, str]) -> None:
    with path.open("a", encoding="utf-8") as output:
        for key, value in values.items():
            output.write(f"{key}={value}\n")


def verify_adjusted_close(path: Path, expected_session: str | pd.Timestamp) -> None:
    """Require a non-null adjusted close for the expected core-signal date."""
    expected = _as_date(expected_session)
    frame = pd.read_csv(path, usecols=["Date", "Adj Close"], parse_dates=["Date"])
    frame["Adj Close"] = pd.to_numeric(frame["Adj Close"], errors="coerce")
    available = frame.loc[frame["Adj Close"].notna(), "Date"].dt.normalize()
    if available.empty:
        raise ValueError(f"{path} contains no valid adjusted closes")
    latest = available.max()
    if expected not in set(available):
        raise ValueError(
            f"{path} is stale: expected {expected:%Y-%m-%d}, latest valid row is "
            f"{latest:%Y-%m-%d}"
        )
    print(f"verified {path}: adjusted close available through {expected:%Y-%m-%d}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--now", help="UTC test override, for example 2026-09-01T04:17:00Z")
    parser.add_argument("--force", action="store_true", help="bypass the calendar gate")
    parser.add_argument("--github-output", type=Path, help="append step outputs to this file")
    parser.add_argument("--verify-data", type=Path, help="validate a Yahoo-format CSV")
    parser.add_argument("--expected-session", help="required Date row for --verify-data")
    args = parser.parse_args(argv)

    if args.verify_data:
        if not args.expected_session:
            parser.error("--expected-session is required with --verify-data")
        verify_adjusted_close(args.verify_data, args.expected_session)
        return 0

    decision = refresh_decision(args.now)
    forced = args.force or os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch"
    should_refresh = forced or decision.should_refresh
    reason = "manual workflow dispatch" if forced else decision.reason
    values = {
        "should_refresh": str(should_refresh).lower(),
        "market_date": decision.market_date.strftime("%Y-%m-%d"),
        "target_session": decision.target_session.strftime("%Y-%m-%d"),
        "market_close": decision.market_close.isoformat(),
        "reason": reason,
    }

    print(f"should_refresh={values['should_refresh']}")
    print(f"reason={reason}")
    if args.github_output:
        _write_github_output(args.github_output, values)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

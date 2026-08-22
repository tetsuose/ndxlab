"""Tests for the U.S. equity month-end refresh gate."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from market_schedule import (
    is_last_trading_day,
    last_trading_day,
    next_trading_day,
    refresh_decision,
    verify_adjusted_close,
)


class MarketScheduleTests(unittest.TestCase):
    def test_first_of_month_targets_prior_month_end(self) -> None:
        ready = refresh_decision("2026-09-01T04:17:00Z")

        self.assertTrue(ready.should_refresh)
        self.assertEqual(ready.market_date, pd.Timestamp("2026-09-01"))
        self.assertEqual(ready.target_session, pd.Timestamp("2026-08-31"))

    def test_other_calendar_days_are_skipped(self) -> None:
        decision = refresh_decision("2026-09-02T04:17:00Z")

        self.assertFalse(decision.should_refresh)
        self.assertEqual(decision.target_session, pd.Timestamp("2026-08-31"))

    def test_weekend_and_holiday_are_reflected_in_month_end(self) -> None:
        # Memorial Day was Monday 2021-05-31, so Friday the 28th was month-end.
        self.assertEqual(last_trading_day("2021-05-15"), pd.Timestamp("2021-05-28"))
        self.assertTrue(is_last_trading_day("2021-05-28"))
        self.assertEqual(next_trading_day("2021-05-28"), pd.Timestamp("2021-06-01"))
        decision = refresh_decision("2021-06-01T04:17:00Z")
        self.assertTrue(decision.should_refresh)
        self.assertEqual(decision.target_session, pd.Timestamp("2021-05-28"))

    def test_nasdaq_2026_independence_day_observance_is_closed(self) -> None:
        self.assertEqual(next_trading_day("2026-07-02"), pd.Timestamp("2026-07-06"))
        self.assertEqual(last_trading_day("2026-07-01"), pd.Timestamp("2026-07-31"))

    def test_core_price_guard_rejects_stale_month_end_data(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "qqq.csv"
            pd.DataFrame(
                {"Date": ["2026-08-28"], "Adj Close": [700.0]}
            ).to_csv(path, index=False)

            with self.assertRaisesRegex(ValueError, "expected 2026-08-31"):
                verify_adjusted_close(path, "2026-08-31")

            pd.DataFrame(
                {
                    "Date": ["2026-08-28", "2026-08-31"],
                    "Adj Close": [700.0, 705.0],
                }
            ).to_csv(path, index=False)
            verify_adjusted_close(path, "2026-08-31")


if __name__ == "__main__":
    unittest.main()

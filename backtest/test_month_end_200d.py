"""Unit tests for the production month-end 200-day trend signal."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from strategies import month_end_200_day_trend_signal


class MonthEnd200DaySignalTests(unittest.TestCase):
    @staticmethod
    def _frame(end: str = "2024-04-01") -> pd.DataFrame:
        index = pd.bdate_range("2023-01-02", end)
        return pd.DataFrame(
            {
                "qqq": np.arange(1.0, len(index) + 1.0),
                "tbill": 0.0,
            },
            index=index,
        )

    def test_uses_200_daily_closes_ending_on_month_end(self) -> None:
        frame = self._frame()
        decision_day = pd.Timestamp("2024-04-01")

        signal = month_end_200_day_trend_signal(
            frame, pd.DatetimeIndex([decision_day])
        ).iloc[0]
        expected_date = pd.Timestamp("2024-03-29")
        expected_sma = frame["qqq"].rolling(200).mean().at[expected_date]

        self.assertEqual(signal["signal_date"], expected_date)
        self.assertAlmostEqual(signal["signal_price"], frame.at[expected_date, "qqq"])
        self.assertAlmostEqual(signal["sma200"], expected_sma)

    def test_midmonth_query_still_uses_prior_completed_month(self) -> None:
        frame = self._frame("2024-04-15")

        signal = month_end_200_day_trend_signal(
            frame, pd.DatetimeIndex([pd.Timestamp("2024-04-15")])
        ).iloc[0]

        self.assertEqual(signal["signal_date"], pd.Timestamp("2024-03-29"))

    def test_requires_200_observations(self) -> None:
        index = pd.bdate_range("2024-01-02", periods=199)
        frame = pd.DataFrame({"qqq": 100.0, "tbill": 0.0}, index=index)
        decision_day = index[-1] + pd.offsets.BDay(1)

        with self.assertRaisesRegex(ValueError, "200-day trend signal unavailable"):
            month_end_200_day_trend_signal(
                frame, pd.DatetimeIndex([decision_day])
            )


if __name__ == "__main__":
    unittest.main()

"""Tests for the USO fair-value model (calendar, roll weights, pricing)."""

from __future__ import annotations

import unittest

import pandas as pd

from uso_model import (
    DATA,
    Anchor,
    Contract,
    anchor_from_uscf,
    cl_last_trade_date,
    fair_value,
    fill_prices,
    five_day_roll_windows,
    front_contract,
    holdings_after,
    load_roll_windows,
    parse_uscf_roll_csv,
    pre2020_roll_windows,
    roll_anchor,
)
from uso_scenario import scenario_nav

X26, Z26, V26 = Contract(2026, 11), Contract(2026, 12), Contract(2026, 10)
USCF_2026 = """USCF Roll Dates 2026,,
FUND,Roll Begin,Roll End
USO,2-Jan-26,8-Jan-26
USO,2-Feb-26,6-Feb-26
USO,2-Mar-26,6-Mar-26
USO,1-Apr-26,8-Apr-26
USO,1-May-26,7-May-26
USO,1-Jun-26,5-Jun-26
USO,1-Jul-26,8-Jul-26
USO,3-Aug-26,7-Aug-26
USO,1-Sep-26,8-Sep-26
USO,1-Oct-26,7-Oct-26
USO,2-Nov-26,6-Nov-26
USO,1-Dec-26,7-Dec-26
USL,6-Jan-26,
"""


class CalendarTests(unittest.TestCase):
    def test_cl_last_trade_dates_match_exchange_history(self) -> None:
        cases = {
            (2020, 5): "2020-04-21",  # the negative-price contract, 25th on a Saturday
            (2020, 2): "2020-01-21",  # MLK day inside the count
            (2026, 8): "2026-07-21",
            (2026, 9): "2026-08-20",
            (2026, 10): "2026-09-22",
            (2026, 11): "2026-10-20",
        }
        for (year, month), expected in cases.items():
            self.assertEqual(cl_last_trade_date(year, month), pd.Timestamp(expected), (year, month))

    def test_front_contract_switches_after_last_trade_date(self) -> None:
        self.assertEqual(front_contract("2026-09-22"), V26)
        self.assertEqual(front_contract("2026-09-23"), X26)
        self.assertEqual(front_contract("2020-04-21"), Contract(2020, 5))
        self.assertEqual(front_contract("2020-04-22"), Contract(2020, 6))

    def test_contract_parsing(self) -> None:
        for text in ["CLX26", "CLX26.NYM", "X26", "2026-11", "WTI CRUDE FUTURE NOV26"]:
            self.assertEqual(Contract.parse(text), X26, text)
        self.assertEqual(Contract.parse("CLX6", reference="2026-09-22"), X26)
        self.assertEqual(Contract.parse("CLF7", reference="2026-09-22"), Contract(2027, 1))
        self.assertEqual(X26.code, "CLX26")
        self.assertEqual(X26.shift(2), Contract(2027, 1))


class RollTests(unittest.TestCase):
    def test_official_csv_parsing(self) -> None:
        windows = parse_uscf_roll_csv(USCF_2026)
        self.assertEqual(len(windows), 12)
        september = windows[8]
        self.assertEqual((september.first, september.second), (V26, X26))
        self.assertEqual(len(september.sessions), 5)  # Labor Day skipped

    def test_five_day_rule_reproduces_published_2026_calendar(self) -> None:
        official = [(w.begin, w.end) for w in parse_uscf_roll_csv(USCF_2026)]
        rule = [(w.begin, w.end) for w in five_day_roll_windows("2026-01-01", "2026-12-31")]
        self.assertEqual(rule, official)

    def test_pre2020_rule_reproduces_published_early_2020_windows(self) -> None:
        rule = [(str(w.begin.date()), str(w.end.date())) for w in pre2020_roll_windows("2020-01-01", "2020-04-30")]
        self.assertEqual(rule, [
            ("2020-01-07", "2020-01-10"), ("2020-02-06", "2020-02-11"),
            ("2020-03-06", "2020-03-11"), ("2020-04-07", "2020-04-13"),
        ])

    def test_holdings_step_20_percent_per_roll_day(self) -> None:
        windows = parse_uscf_roll_csv(USCF_2026)
        self.assertEqual(holdings_after("2026-08-31", windows), {V26: 1.0})
        after_first = holdings_after("2026-09-01", windows)
        self.assertAlmostEqual(after_first[V26], 0.8)
        self.assertAlmostEqual(after_first[X26], 0.2)
        self.assertAlmostEqual(holdings_after("2026-09-04", windows)[X26], 0.8)
        self.assertEqual(holdings_after("2026-09-08", windows), {X26: 1.0})
        self.assertEqual(holdings_after("2026-09-22", windows), {X26: 1.0})

    def test_loaded_windows_chain_without_gaps(self) -> None:
        windows = load_roll_windows()
        for previous, current in zip(windows, windows[1:]):
            self.assertEqual(previous.second, current.first, current.begin)
            self.assertLess(previous.end, current.begin)
            self.assertGreater(current.first.last_trade_date(), current.end)


class PricingTests(unittest.TestCase):
    anchor = Anchor(pd.Timestamp("2026-09-22"), 145.54389, {X26: 90.52, Z26: 87.98}, {X26: 1.0})

    def test_single_contract_is_a_ratio(self) -> None:
        value = fair_value(self.anchor, {X26: 89.62}, net_carry=0.0)
        self.assertAlmostEqual(value, 145.54389 * 89.62 / 90.52, places=10)

    def test_carry_accrues_by_calendar_day(self) -> None:
        flat = fair_value(self.anchor, {X26: 90.52}, on="2026-09-25", net_carry=0.0365)
        self.assertAlmostEqual(flat, 145.54389 * (1 + 0.0365 * 3 / 365), places=10)

    def test_proxy_month_moves_by_same_percentage(self) -> None:
        filled = fill_prices(self.anchor, {Z26: 87.98 * 1.01})
        self.assertAlmostEqual(filled[X26], 90.52 * 1.01, places=10)

    def test_roll_anchor_is_consistent_with_direct_pricing(self) -> None:
        windows = parse_uscf_roll_csv(USCF_2026)
        start = Anchor(pd.Timestamp("2026-09-30"), 150.0, {X26: 92.0, Z26: 89.0}, {X26: 1.0})
        rolled = roll_anchor(start, "2026-10-01", {X26: 93.0, Z26: 90.0}, windows, net_carry=0.0)
        self.assertAlmostEqual(rolled.nav, 150.0 * 93.0 / 92.0, places=10)
        self.assertAlmostEqual(rolled.weights[X26], 0.8)
        self.assertAlmostEqual(rolled.weights[Z26], 0.2)
        later = fair_value(rolled, {X26: 94.0, Z26: 90.5}, net_carry=0.0)
        expected = rolled.nav * (1 + 0.8 * (94.0 / 93.0 - 1) + 0.2 * (90.5 / 90.0 - 1))
        self.assertAlmostEqual(later, expected, places=10)

    def test_uscf_anchor_normalises_futures_and_swaps(self) -> None:
        holdings = [
            {"holdingtype": "Futures", "possessionname": "Hold", "name": "WTI CRUDE FUTURE NOV26",
             "shares": 19596.0, "settlementprice": 90.52, "contractprice": 90.52, "asofdate": "2026-09-22T05:00:00"},
            {"holdingtype": "Swap", "possessionname": "Hold", "name": "TRS X", "marketvalue": 267377516.39},
            {"holdingtype": "Cash", "possessionname": "Hold", "name": "US DOLLARS", "marketvalue": 1.0e9},
        ]
        dailyprice = {"displaydate": "2026-09-22T05:00:00", "navextended": 145.54389, "nav": 145.54,
                      "navtotal": 1997386569.23, "so": 13723603.0}
        anchor, info = anchor_from_uscf(holdings, dailyprice)
        self.assertEqual(anchor.weights, {X26: 1.0})
        self.assertAlmostEqual(info["futures_share_of_nav"], 0.8881, places=4)
        self.assertAlmostEqual(anchor.multiplier(), 145.54389 / 90.52, places=10)


class ScenarioTests(unittest.TestCase):
    windows = parse_uscf_roll_csv(USCF_2026)
    anchor = Anchor(pd.Timestamp("2026-09-23"), 148.19436, {X26: 92.16}, {X26: 1.0})

    def test_constant_spread_roll_leaves_uso_proportional_to_quoted_month(self) -> None:
        # With an unchanged relative spread the roll neither adds nor loses value.
        value = scenario_nav(self.anchor, self.windows, X26, 80.0, "2026-10-09", 0.03, 0.03, net_carry=0.0)
        self.assertAlmostEqual(value, 148.19436 * 80.0 / 92.16, places=8)

    def test_next_month_quote_scales_by_spread(self) -> None:
        value = scenario_nav(self.anchor, self.windows, Z26, 80.0, "2026-10-09", 0.02, 0.02, net_carry=0.0)
        self.assertAlmostEqual(value, 148.19436 * 80.0 * 1.02 / 92.16, places=8)

    def test_pre_roll_hit_ignores_future_spread(self) -> None:
        values = {scenario_nav(self.anchor, self.windows, X26, 80.0, "2026-09-30", 0.03, s, net_carry=0.0)
                  for s in (0.01, 0.035)}
        self.assertEqual(len({round(v, 10) for v in values}), 1)

    def test_narrowing_after_roll_is_a_gain(self) -> None:
        narrow = scenario_nav(self.anchor, self.windows, X26, 80.0, "2026-10-09", 0.03, 0.01, net_carry=0.0)
        wide = scenario_nav(self.anchor, self.windows, X26, 80.0, "2026-10-09", 0.03, 0.035, net_carry=0.0)
        base = 148.19436 * 80.0 / 92.16
        self.assertGreater(narrow, base)
        self.assertLess(wide, base)


@unittest.skipUnless((DATA / "uso_nav_history.csv").exists(), "USO cache not downloaded")
class OfficialNavRegressionTests(unittest.TestCase):
    def test_recent_official_nav_reproduced_within_3bp(self) -> None:
        import uso_research

        inputs = uso_research.load_inputs()
        settles, _ = uso_research.settlement_table(inputs["eia"], inputs["yahoo"])
        attribution = uso_research.daily_attribution(inputs, settles)
        recent = attribution.loc["2026-07-23":"2026-09-22"]
        self.assertGreaterEqual(len(recent), 40)
        self.assertLess(recent["resid_bp"].abs().max(), 3.0)


if __name__ == "__main__":
    unittest.main()

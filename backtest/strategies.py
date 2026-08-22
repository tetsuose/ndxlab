"""The three strategies from the article, implemented on the master frame.

1. dca(asset)            -- $10k on the first trading day of each month
2. three_signal(...)     -- CAPE + DD + VIX dynamic position framework

Article rules (2026-06-25, Asa @app_sail), with our interpretation of the
ambiguous parts marked [I]:

Signals, evaluated once on the first trading day of each month, 5-day
smoothed, using data through the previous close:
  low signals  : CAPE percentile < 20% | NDX drawdown from ATH > 20% | VIX > 40
  fast crash   : NDX fell > 12% over the last 25 trading days
  expensive    : CAPE percentile > 70% and NDX within 5% of its ATH [I: 5%]
  overheated   : CAPE percentile > 85% or VIX < 12

Decision tree:
  >= 2 low signals (big bottom):
      contribute 3x this month, deploy the ENTIRE ammo reserve, buy TQQQ;
      start a 6-month lever-up: [I] in each of the next 6 "normal" months,
      convert 1/6 of the QQQ position held at trigger time into TQQQ, and
      route that month's base contribution into TQQQ as well.
  == 1 low signal (small bottom):
      contribute 2x, buy QQQ. [I: ammo stays put -- the tree only fires the
      full ammo deploy at big bottoms.]
  == 0 low signals, in order:
      fast crash        -> sell 50% of TQQQ into ammo; contribute 1x to QQQ;
                           cancel any running lever-up.
      expensive         -> skip buying: the month's contribution goes into
                           ammo as cash; cancel lever-up.
      overheated streak >= 6 months
                        -> sell 1/12 of TQQQ into ammo; contribute 1x to QQQ;
                           cancel lever-up.
      otherwise         -> contribute 1x to QQQ; drip 1/6 of ammo into QQQ;
                           continue lever-up if one is running.

Ammo reserve earns the 3-month T-bill rate daily.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from metrics import max_drawdown, xirr


@dataclass
class Result:
    name: str
    start: str
    values: pd.Series  # daily total portfolio value
    cashflows: list[tuple[pd.Timestamp, float]]  # negative = money in
    events: pd.DataFrame | None = None
    diag: dict = field(default_factory=dict)

    @property
    def contributions(self) -> float:
        return -sum(cf for _, cf in self.cashflows if cf < 0)

    @property
    def terminal(self) -> float:
        return float(self.values.iloc[-1])

    def metrics(self) -> dict:
        flows = list(self.cashflows) + [(self.values.index[-1], self.terminal)]
        return {
            "strategy": self.name,
            "start": self.start,
            "irr_pct": xirr(flows) * 100,
            "mdd_pct": max_drawdown(self.values) * 100,
            "contributions": self.contributions,
            "terminal": self.terminal,
            "multiple": self.terminal / self.contributions,
        }


def dca(df: pd.DataFrame, asset: str, start: str, end: str, monthly: float = 10_000.0,
        name: str | None = None) -> Result:
    from data import decision_days

    days = decision_days(df, start, end)
    px = df[asset]
    shares = 0.0
    flows = []
    for d in days:
        shares += monthly / px.loc[d]
        flows.append((d, -monthly))
    path = shares_path_value(df, days, px, monthly)
    return Result(name or f"DCA {asset.upper()}", start, path, flows)


def shares_path_value(df: pd.DataFrame, days: pd.DatetimeIndex, px: pd.Series,
                      monthly: float) -> pd.Series:
    """Daily value path of a simple DCA position."""
    idx = df.index[(df.index >= days[0]) & (df.index <= df.index[-1])]
    buys = pd.Series(0.0, index=idx)
    for d in days:
        buys.loc[d] = monthly / px.loc[d]
    shares = buys.cumsum()
    return (shares * px.reindex(idx)).rename("value")


# ---------------------------------------------------------------------------

def constant_mix(df: pd.DataFrame, start: str, end: str, w: float = 0.75,
                 budget: float = 100_000.0, name: str | None = None) -> Result:
    """Lump-sum constant mix used by the public reference model.

    Deploy `w` of the budget into QQQ on the first decision day, keep the
    rest in cash earning the 3M T-bill daily, and rebalance back to the
    target weight on every decision day. No signals, no schedule.
    """
    from data import decision_days

    days = decision_days(df, start, end)
    dayset = set(days)
    idx = df.index[(df.index >= days[0]) & (df.index <= pd.Timestamp(end))]

    q_sh = w * budget / float(df.at[days[0], "qqq"])
    cash = (1 - w) * budget
    values = pd.Series(0.0, index=idx)
    for d in idx:
        if d != days[0]:
            cash *= (1.0 + float(df.at[d, "tbill"])) ** (1 / 252)
        px = float(df.at[d, "qqq"])
        v = q_sh * px + cash
        if d in dayset and d != days[0]:
            q_sh = w * v / px
            cash = (1 - w) * v
        values.loc[d] = v
    return Result(name or f"CM {int(round(w * 100))}/{int(round(100 - w * 100))}",
                  start, values, [(days[0], -budget)])


def ten_month_trend_signal(
    df: pd.DataFrame, days: pd.DatetimeIndex | None = None
) -> pd.DataFrame:
    """Point-in-time 10-month QQQ trend state for monthly decision days.

    Each first-trading-day decision uses the previous completed month's
    dividend-adjusted QQQ close and its trailing 10-month simple average.
    """
    from data import decision_days

    if days is None:
        days = decision_days(df, str(df.index[0].date()), str(df.index[-1].date()))
    month_end = df["qqq"].resample("ME").last().dropna()
    monthly = pd.DataFrame(
        {
            "signal_price": month_end,
            "sma10": month_end.rolling(10, min_periods=10).mean(),
        }
    )
    rows = []
    for decision_day in days:
        available = monthly.loc[monthly.index < decision_day].dropna()
        if available.empty:
            raise ValueError(
                f"10-month trend signal unavailable before {decision_day.date()}"
            )
        signal_month, row = available.iloc[-1].name, available.iloc[-1]
        rows.append(
            {
                "decision_day": decision_day,
                "signal_month": signal_month,
                "signal_price": float(row["signal_price"]),
                "sma10": float(row["sma10"]),
                "above": bool(row["signal_price"] >= row["sma10"]),
                "distance_pct": float(row["signal_price"] / row["sma10"] - 1.0),
            }
        )
    return pd.DataFrame(rows).set_index("decision_day")


def month_end_200_day_trend_signal(
    df: pd.DataFrame, days: pd.DatetimeIndex | None = None
) -> pd.DataFrame:
    """Point-in-time 200-day QQQ trend state for monthly decisions.

    The average uses every dividend-adjusted QQQ trading-day close.  A signal
    is frozen only at the final observed trading session of each calendar
    month, then made available to the next month's first trading session.
    """
    from data import decision_days

    if days is None:
        days = decision_days(df, str(df.index[0].date()), str(df.index[-1].date()))

    price = df["qqq"].dropna().sort_index()
    daily = pd.DataFrame(
        {
            "signal_price": price,
            "sma200": price.rolling(200, min_periods=200).mean(),
        }
    )
    month_end = daily.groupby(daily.index.to_period("M"), group_keys=False).tail(1)
    month_end = month_end.dropna(subset=["sma200"])

    rows = []
    for decision_day in days:
        available = month_end.loc[month_end.index < decision_day]
        if available.empty:
            raise ValueError(
                f"month-end 200-day trend signal unavailable before "
                f"{decision_day.date()}"
            )
        signal_date, row = available.iloc[-1].name, available.iloc[-1]
        rows.append(
            {
                "decision_day": decision_day,
                "signal_date": signal_date,
                "signal_price": float(row["signal_price"]),
                "sma200": float(row["sma200"]),
                "above": bool(row["signal_price"] >= row["sma200"]),
                "distance_pct": float(row["signal_price"] / row["sma200"] - 1.0),
            }
        )
    return pd.DataFrame(rows).set_index("decision_day")


def _monthly_trend_result(
    df: pd.DataFrame,
    start: str,
    end: str,
    signals: pd.DataFrame,
    budget: float,
    risk_on_weight: float,
    transaction_cost_bps: float,
    name: str,
    rebalance_while_on: bool,
) -> Result:
    """Execute a precomputed monthly trend state on its decision dates."""
    if not 0.0 <= risk_on_weight <= 1.0:
        raise ValueError("risk_on_weight must be between 0 and 1")

    days = pd.DatetimeIndex(signals.index)
    dayset = set(days)
    idx = df.index[(df.index >= days[0]) & (df.index <= pd.Timestamp(end))]

    q_sh = 0.0
    cash = budget
    values = pd.Series(0.0, index=idx)
    previous_signal: bool | None = None
    for d in idx:
        if d != days[0]:
            cash *= (1.0 + float(df.at[d, "tbill"])) ** (1 / 252)
        px = float(df.at[d, "qqq"])
        if d in dayset:
            signal_on = bool(signals.at[d, "above"])
            should_rebalance = (
                rebalance_while_on
                or previous_signal is None
                or signal_on != previous_signal
            )
            if should_rebalance:
                target = risk_on_weight if signal_on else 0.0
                gross_value = q_sh * px + cash
                current_weight = q_sh * px / gross_value if gross_value > 0 else 0.0
                turnover = (
                    0.0 if previous_signal is None else abs(target - current_weight)
                )
                net_value = gross_value * (
                    1.0 - turnover * transaction_cost_bps / 10_000.0
                )
                q_sh = target * net_value / px
                cash = (1.0 - target) * net_value
            previous_signal = signal_on
        values.loc[d] = q_sh * px + cash

    return Result(
        name,
        start,
        values,
        [(days[0], -budget)],
        diag={
            "signals": signals,
            "risk_on_weight": risk_on_weight,
            "transaction_cost_bps": transaction_cost_bps,
            "rebalance_while_on": rebalance_while_on,
        },
    )


def ten_month_trend(
    df: pd.DataFrame,
    start: str,
    end: str,
    budget: float = 100_000.0,
    risk_on_weight: float = 1.0,
    transaction_cost_bps: float = 10.0,
    name: str | None = None,
    rebalance_while_on: bool = True,
) -> Result:
    """Monthly QQQ / T-bill trend strategy with a configurable risk-on mix.

    The signal is evaluated with the previous completed month, executed on
    the first trading day, and charged ``transaction_cost_bps`` on turnover.
    Above the average, QQQ starts at ``risk_on_weight``; below it, QQQ is
    reduced to zero and the portfolio holds T-bills. When
    ``rebalance_while_on`` is true, the risk-on mix is restored every month.
    When false, it is restored only on the initial entry or after reopening.
    """
    from data import decision_days

    days = decision_days(df, start, end)
    signals = ten_month_trend_signal(df, days)
    return _monthly_trend_result(
        df,
        start,
        end,
        signals,
        budget,
        risk_on_weight,
        transaction_cost_bps,
        name or f"10-month SMA constant mix {int(round(risk_on_weight * 100))}/{int(round(100 - risk_on_weight * 100))}",
        rebalance_while_on,
    )


def ten_month_trend_entry_mix(
    df: pd.DataFrame,
    start: str,
    end: str,
    budget: float = 100_000.0,
    risk_on_weight: float = 0.75,
    transaction_cost_bps: float = 10.0,
    name: str | None = None,
) -> Result:
    """10-month SMA rule that restores its mix only when opening QQQ.

    The portfolio enters at ``risk_on_weight`` QQQ and holds that share count
    while the signal remains on, so its live allocation may drift. It exits
    QQQ fully when the signal turns off and restores the entry mix when the
    signal later turns on again.
    """
    return ten_month_trend(
        df,
        start,
        end,
        budget=budget,
        risk_on_weight=risk_on_weight,
        transaction_cost_bps=transaction_cost_bps,
        name=name or f"10-month SMA entry mix {int(round(risk_on_weight * 100))}/{int(round(100 - risk_on_weight * 100))}",
        rebalance_while_on=False,
    )


def month_end_200_day_trend(
    df: pd.DataFrame,
    start: str,
    end: str,
    budget: float = 100_000.0,
    risk_on_weight: float = 1.0,
    transaction_cost_bps: float = 10.0,
    name: str | None = None,
    rebalance_while_on: bool = True,
) -> Result:
    """Month-end 200-day QQQ / T-bill trend strategy.

    The final trading-day close of each completed month is compared with the
    200-day SMA ending at that same close.  The resulting state is executed
    on the next month's first trading session.
    """
    from data import decision_days

    days = decision_days(df, start, end)
    signals = month_end_200_day_trend_signal(df, days)
    return _monthly_trend_result(
        df,
        start,
        end,
        signals,
        budget,
        risk_on_weight,
        transaction_cost_bps,
        name or f"month-end 200-day SMA constant mix {int(round(risk_on_weight * 100))}/{int(round(100 - risk_on_weight * 100))}",
        rebalance_while_on,
    )


def month_end_200_day_trend_entry_mix(
    df: pd.DataFrame,
    start: str,
    end: str,
    budget: float = 100_000.0,
    risk_on_weight: float = 0.75,
    transaction_cost_bps: float = 10.0,
    name: str | None = None,
) -> Result:
    """Month-end 200-day SMA rule that restores its mix only on entry."""
    return month_end_200_day_trend(
        df,
        start,
        end,
        budget=budget,
        risk_on_weight=risk_on_weight,
        transaction_cost_bps=transaction_cost_bps,
        name=name or f"month-end 200-day SMA entry mix {int(round(risk_on_weight * 100))}/{int(round(100 - risk_on_weight * 100))}",
        rebalance_while_on=False,
    )


# ---------------------------------------------------------------------------

@dataclass
class Params:
    monthly: float = 10_000.0
    cape_cheap: float = 0.20
    cape_rich: float = 0.70
    cape_bubble: float = 0.85
    dd_deep: float = -0.20
    crash_25d: float = -0.12
    vix_panic: float = 40.0
    vix_calm: float = 12.0
    near_high_level: float = 0.95
    lever_up_months: int = 6
    ammo_drip: float = 1 / 6
    overheat_trim: float = 1 / 12
    overheat_streak_min: int = 6
    big_bottom_mult: float = 3.0
    small_bottom_mult: float = 2.0


def three_signal(df: pd.DataFrame, start: str, end: str, p: Params = Params()) -> Result:
    from data import decision_days

    days = set(decision_days(df, start, end))
    idx = df.index[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]

    q_sh = 0.0   # QQQ shares
    t_sh = 0.0   # TQQQ shares
    ammo = 0.0   # cash reserve, earns t-bill
    lever_left = 0
    lever_chunk = 0.0  # QQQ shares to convert per lever-up month
    overheat_streak = 0

    flows: list[tuple[pd.Timestamp, float]] = []
    values = pd.Series(0.0, index=idx)
    events = []

    for d in idx:
        row = df.loc[d]
        qqq_px, tqqq_px = row["qqq"], row["tqqq"]

        # ammo earns interest every trading day
        ammo *= (1.0 + row["tbill"]) ** (1 / 252)

        if d in days:
            low_cape = row["cape_pct"] < p.cape_cheap
            low_dd = row["dd"] < p.dd_deep
            low_vix = row["vix5"] > p.vix_panic
            n_low = int(low_cape) + int(low_dd) + int(low_vix)

            crash = row["crash25"] < p.crash_25d
            expensive = (row["cape_pct"] > p.cape_rich) and bool(row["near_high"])
            overheated = (row["cape_pct"] > p.cape_bubble) or (row["vix5"] < p.vix_calm)
            overheat_streak = overheat_streak + 1 if (n_low == 0 and overheated) else 0

            action = ""
            if n_low >= 2:
                amt = p.monthly * p.big_bottom_mult
                flows.append((d, -amt))
                spend = amt + ammo
                t_sh += spend / tqqq_px
                ammo = 0.0
                lever_left = p.lever_up_months
                lever_chunk = q_sh / p.lever_up_months
                action = f"BIG_BOTTOM buy TQQQ {spend:,.0f}"
            elif n_low == 1:
                amt = p.monthly * p.small_bottom_mult
                flows.append((d, -amt))
                q_sh += amt / qqq_px
                action = f"SMALL_BOTTOM buy QQQ {amt:,.0f}"
            else:
                if crash:
                    sold = t_sh * 0.5 * tqqq_px
                    t_sh *= 0.5
                    ammo += sold
                    flows.append((d, -p.monthly))
                    q_sh += p.monthly / qqq_px
                    lever_left = 0
                    action = f"FAST_CRASH sell half TQQQ {sold:,.0f} -> ammo"
                elif expensive:
                    flows.append((d, -p.monthly))
                    ammo += p.monthly
                    lever_left = 0
                    action = "EXPENSIVE skip, cash -> ammo"
                elif overheat_streak >= p.overheat_streak_min:
                    sold = t_sh * p.overheat_trim * tqqq_px
                    t_sh *= 1.0 - p.overheat_trim
                    ammo += sold
                    flows.append((d, -p.monthly))
                    q_sh += p.monthly / qqq_px
                    action = f"OVERHEAT trim TQQQ {sold:,.0f} -> ammo"
                else:
                    flows.append((d, -p.monthly))
                    if lever_left > 0:
                        t_sh += p.monthly / tqqq_px
                        conv = min(lever_chunk, q_sh)
                        q_sh -= conv
                        t_sh += conv * qqq_px / tqqq_px
                        lever_left -= 1
                        action = f"LEVER_UP convert {conv * qqq_px:,.0f} QQQ->TQQQ"
                    else:
                        q_sh += p.monthly / qqq_px
                        drip = ammo * p.ammo_drip
                        if drip > 1e-9:
                            ammo -= drip
                            q_sh += drip / qqq_px
                            action = f"NORMAL +drip {drip:,.0f}"
                        else:
                            action = "NORMAL"

            events.append({
                "date": d, "action": action, "n_low": n_low,
                "cape_pct": row["cape_pct"], "dd": row["dd"], "vix5": row["vix5"],
                "crash25": row["crash25"],
                "value_qqq": q_sh * qqq_px, "value_tqqq": t_sh * tqqq_px, "ammo": ammo,
            })

        values.loc[d] = q_sh * qqq_px + t_sh * tqqq_px + ammo

    ev = pd.DataFrame(events).set_index("date")
    return Result("三信号", start, values, flows, events=ev)

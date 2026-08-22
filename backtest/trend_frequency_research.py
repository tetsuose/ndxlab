"""Compare monthly, weekly, and daily implementations of the QQQ SMA rule.

The portfolio contract matches the public strategy page:

* the signal is formed at an observed close and executed at the next close;
* an entry or re-entry invests 75% in QQQ and leaves 25% in 3M T-bills;
* no rebalancing occurs while the signal remains on;
* a risk-off transition sells the entire QQQ sleeve;
* transaction costs are charged on one-way portfolio turnover.

Primary lookbacks use the common Faber equivalence: 10 month-end closes,
40 weekly closes, and 200 daily closes.  Sensitivity grids include the
calendar-matched alternatives (43 weeks and 210 trading days).
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from data import build_master
from strategies import ten_month_trend_entry_mix


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = ROOT / "results" / "trend_frequency"
PRIMARY_RULES = {
    "Monthly 10M": ("monthly", 10),
    "Weekly 40W": ("weekly", 40),
    "Daily 200D": ("daily", 200),
}
CRASH_WINDOWS = {
    "Dot-com bear": ("2000-01-01", "2002-12-31"),
    "Global financial crisis": ("2007-01-01", "2009-12-31"),
    "COVID crash": ("2020-01-01", "2020-06-30"),
    "2022 rate shock": ("2021-11-01", "2023-03-31"),
}


@dataclass
class FrequencyRun:
    label: str
    frequency: str
    lookback: int
    path: pd.DataFrame
    actions: pd.DataFrame
    schedule: pd.DataFrame


def _observations(price: pd.Series, frequency: str) -> pd.Series:
    """Return actual observation dates rather than synthetic period labels."""
    price = price.dropna().sort_index()
    if frequency == "daily":
        return price
    if frequency == "weekly":
        periods = price.index.to_period("W-FRI")
    elif frequency == "monthly":
        periods = price.index.to_period("M")
    else:
        raise ValueError(f"Unsupported frequency: {frequency}")
    return price.groupby(periods, group_keys=False).tail(1)


def build_schedule(
    df: pd.DataFrame, frequency: str, lookback: int
) -> pd.DataFrame:
    """Map close-based observations to their next-session execution dates."""
    obs = _observations(df["qqq"], frequency)
    frame = pd.DataFrame(
        {
            "observation_date": obs.index,
            "signal_price": obs.values,
            "sma": obs.rolling(lookback, min_periods=lookback).mean().values,
        },
        index=obs.index,
    ).dropna(subset=["sma"])
    frame["above"] = frame["signal_price"] >= frame["sma"]
    frame["distance"] = frame["signal_price"] / frame["sma"] - 1.0

    positions = df.index.searchsorted(frame.index, side="right")
    valid = positions < len(df.index)
    frame = frame.loc[valid].copy()
    frame["execution_date"] = df.index[positions[valid]]
    if frame["execution_date"].duplicated().any():
        raise AssertionError("Multiple observations mapped to one execution date")
    if not (frame["observation_date"] < frame["execution_date"]).all():
        raise AssertionError("Signal observation must precede execution")
    return frame.set_index("execution_date", drop=False)


def simulate(
    df: pd.DataFrame,
    start: str,
    end: str,
    frequency: str,
    lookback: int,
    label: str,
    risk_on_weight: float = 0.75,
    transaction_cost_bps: float = 10.0,
    budget: float = 100_000.0,
) -> FrequencyRun:
    if not 0.0 <= risk_on_weight <= 1.0:
        raise ValueError("risk_on_weight must be between 0 and 1")

    schedule = build_schedule(df, frequency, lookback)
    idx = df.index[
        (df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))
    ]
    if idx.empty:
        raise ValueError("No trading dates in requested interval")
    first_day = idx[0]
    prior = schedule.loc[schedule.index <= first_day]
    if prior.empty:
        raise ValueError(f"Signal unavailable by {first_day.date()}")

    initial = prior.iloc[-1]
    signal_on = bool(initial["above"])
    initial_weight = risk_on_weight if signal_on else 0.0
    first_price = float(df.at[first_day, "qqq"])
    qqq_shares = initial_weight * budget / first_price
    cash = (1.0 - initial_weight) * budget
    previous_signal = signal_on
    actions: list[dict] = [
        {
            "strategy": label,
            "action": "initial_entry" if signal_on else "initial_cash",
            "execution_date": first_day,
            "observation_date": initial["observation_date"],
            "signal_price": float(initial["signal_price"]),
            "sma": float(initial["sma"]),
            "distance": float(initial["distance"]),
            "qqq_price": first_price,
            "target_weight": initial_weight,
            "turnover": 0.0,
            "cost": 0.0,
        }
    ]

    values = []
    equity_weights = []
    risk_states = []
    total_costs = []
    updates = schedule.loc[(schedule.index > first_day) & (schedule.index <= idx[-1])]
    update_map = {date: row for date, row in updates.iterrows()}
    cumulative_cost = 0.0

    for date in idx:
        if date != first_day:
            cash *= (1.0 + float(df.at[date, "tbill"])) ** (1.0 / 252.0)
        price = float(df.at[date, "qqq"])
        row = update_map.get(date)
        if row is not None:
            new_signal = bool(row["above"])
            if new_signal != previous_signal:
                gross_value = qqq_shares * price + cash
                current_weight = (
                    qqq_shares * price / gross_value if gross_value > 0 else 0.0
                )
                target_weight = risk_on_weight if new_signal else 0.0
                turnover = abs(target_weight - current_weight)
                cost = gross_value * turnover * transaction_cost_bps / 10_000.0
                net_value = gross_value - cost
                qqq_shares = target_weight * net_value / price
                cash = (1.0 - target_weight) * net_value
                cumulative_cost += cost
                actions.append(
                    {
                        "strategy": label,
                        "action": "reentry" if new_signal else "exit",
                        "execution_date": date,
                        "observation_date": row["observation_date"],
                        "signal_price": float(row["signal_price"]),
                        "sma": float(row["sma"]),
                        "distance": float(row["distance"]),
                        "qqq_price": price,
                        "target_weight": target_weight,
                        "turnover": turnover,
                        "cost": cost,
                    }
                )
            previous_signal = new_signal

        value = qqq_shares * price + cash
        values.append(value)
        equity_weights.append(qqq_shares * price / value if value else 0.0)
        risk_states.append(previous_signal)
        total_costs.append(cumulative_cost)

    path = pd.DataFrame(
        {
            "value": values,
            "equity_weight": equity_weights,
            "risk_on": risk_states,
            "cumulative_cost": total_costs,
        },
        index=idx,
    )
    action_frame = pd.DataFrame(actions)
    return FrequencyRun(label, frequency, lookback, path, action_frame, schedule)


def simulate_no_trend(
    df: pd.DataFrame,
    start: str,
    end: str,
    risk_on_weight: float = 0.75,
    budget: float = 100_000.0,
) -> pd.DataFrame:
    idx = df.index[
        (df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))
    ]
    first = idx[0]
    qqq_shares = risk_on_weight * budget / float(df.at[first, "qqq"])
    cash = (1.0 - risk_on_weight) * budget
    rows = []
    for date in idx:
        if date != first:
            cash *= (1.0 + float(df.at[date, "tbill"])) ** (1.0 / 252.0)
        price = float(df.at[date, "qqq"])
        value = qqq_shares * price + cash
        rows.append((date, value, qqq_shares * price / value))
    return pd.DataFrame(rows, columns=["date", "value", "equity_weight"]).set_index(
        "date"
    )


def _max_drawdown(values: pd.Series) -> float:
    return float((values / values.cummax() - 1.0).min())


def performance_metrics(run: FrequencyRun, budget: float = 100_000.0) -> dict:
    path = run.path
    years = (path.index[-1] - path.index[0]).days / 365.25
    cagr = (float(path["value"].iloc[-1]) / budget) ** (1.0 / years) - 1.0
    mdd = _max_drawdown(path["value"])
    daily_returns = path["value"].pct_change().dropna()
    exits = int((run.actions["action"] == "exit").sum())
    reentries = int((run.actions["action"] == "reentry").sum())
    transition_actions = run.actions[run.actions["action"].isin(["exit", "reentry"])]
    return {
        "strategy": run.label,
        "frequency": run.frequency,
        "lookback": run.lookback,
        "start": path.index[0].date().isoformat(),
        "end": path.index[-1].date().isoformat(),
        "terminal": float(path["value"].iloc[-1]),
        "cagr": cagr,
        "max_drawdown": mdd,
        "calmar": cagr / abs(mdd) if mdd else np.nan,
        "annualized_volatility": float(daily_returns.std(ddof=1) * math.sqrt(252)),
        "risk_on_share": float(path["risk_on"].mean()),
        "average_equity_weight": float(path["equity_weight"].mean()),
        "exits": exits,
        "reentries": reentries,
        "annual_turnover": float(transition_actions["turnover"].sum() / years),
        "cost_pct_initial": float(transition_actions["cost"].sum() / budget),
    }


def no_trend_metrics(path: pd.DataFrame, budget: float = 100_000.0) -> dict:
    years = (path.index[-1] - path.index[0]).days / 365.25
    cagr = (float(path["value"].iloc[-1]) / budget) ** (1.0 / years) - 1.0
    mdd = _max_drawdown(path["value"])
    daily_returns = path["value"].pct_change().dropna()
    return {
        "strategy": "No trend 75/25",
        "frequency": "none",
        "lookback": 0,
        "start": path.index[0].date().isoformat(),
        "end": path.index[-1].date().isoformat(),
        "terminal": float(path["value"].iloc[-1]),
        "cagr": cagr,
        "max_drawdown": mdd,
        "calmar": cagr / abs(mdd) if mdd else np.nan,
        "annualized_volatility": float(daily_returns.std(ddof=1) * math.sqrt(252)),
        "risk_on_share": 1.0,
        "average_equity_weight": float(path["equity_weight"].mean()),
        "exits": 0,
        "reentries": 0,
        "annual_turnover": 0.0,
        "cost_pct_initial": 0.0,
    }


def episode_table(run: FrequencyRun) -> pd.DataFrame:
    transitions = run.actions[run.actions["action"].isin(["exit", "reentry"])]
    rows = []
    open_exit = None
    for row in transitions.itertuples(index=False):
        if row.action == "exit":
            open_exit = row
        elif row.action == "reentry" and open_exit is not None:
            price_change = row.qqq_price / open_exit.qqq_price - 1.0
            rows.append(
                {
                    "strategy": run.label,
                    "exit_date": open_exit.execution_date,
                    "reentry_date": row.execution_date,
                    "calendar_days_off": (row.execution_date - open_exit.execution_date).days,
                    "exit_price": open_exit.qqq_price,
                    "reentry_price": row.qqq_price,
                    "reentry_price_change": price_change,
                    "saved_money": price_change < 0,
                }
            )
            open_exit = None
    if open_exit is not None:
        rows.append(
            {
                "strategy": run.label,
                "exit_date": open_exit.execution_date,
                "reentry_date": pd.NaT,
                "calendar_days_off": np.nan,
                "exit_price": open_exit.qqq_price,
                "reentry_price": np.nan,
                "reentry_price_change": np.nan,
                "saved_money": np.nan,
            }
        )
    return pd.DataFrame(rows)


def episode_summary(run: FrequencyRun) -> dict:
    episodes = episode_table(run)
    closed = episodes.dropna(subset=["reentry_price_change"])
    saved = closed[closed["saved_money"] == True]  # noqa: E712
    whipsaws = closed[closed["saved_money"] == False]  # noqa: E712
    return {
        "strategy": run.label,
        "closed_episodes": len(closed),
        "saved_episodes": len(saved),
        "whipsaw_episodes": len(whipsaws),
        "saved_share": len(saved) / len(closed) if len(closed) else np.nan,
        "mean_saved_reentry_change": (
            float(saved["reentry_price_change"].mean()) if len(saved) else np.nan
        ),
        "mean_whipsaw_reentry_change": (
            float(whipsaws["reentry_price_change"].mean())
            if len(whipsaws)
            else np.nan
        ),
        "median_days_off": (
            float(closed["calendar_days_off"].median()) if len(closed) else np.nan
        ),
    }


def _peak_and_trough(price: pd.Series, start: str, end: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    sample = price.loc[start:end]
    drawdown = sample / sample.cummax() - 1.0
    trough = drawdown.idxmin()
    peak = sample.loc[:trough].idxmax()
    return peak, trough


def crash_table(df: pd.DataFrame, runs: list[FrequencyRun]) -> pd.DataFrame:
    rows = []
    for event, (window_start, window_end) in CRASH_WINDOWS.items():
        peak, trough = _peak_and_trough(df["qqq"], window_start, window_end)
        qqq_loss = float(df.at[trough, "qqq"] / df.at[peak, "qqq"] - 1.0)
        for run in runs:
            exits = run.actions[
                (run.actions["action"] == "exit")
                & (run.actions["execution_date"] >= peak)
                & (run.actions["execution_date"] <= pd.Timestamp(window_end))
            ]
            first_exit = exits.iloc[0] if not exits.empty else None
            first_exit_date = (
                first_exit["execution_date"] if first_exit is not None else pd.NaT
            )
            first_exit_lag = (
                (first_exit_date - peak).days if first_exit is not None else np.nan
            )

            # The protective exit is the episode that was still in cash at the
            # event trough.  This avoids treating an early one-day whipsaw as
            # the exit that actually protected the portfolio.
            episodes = episode_table(run)
            covering = episodes[
                (episodes["exit_date"] >= peak)
                & (episodes["exit_date"] <= trough)
                & (
                    episodes["reentry_date"].isna()
                    | (episodes["reentry_date"] > trough)
                )
            ]
            exit_row = covering.iloc[-1] if not covering.empty else None
            if exit_row is None:
                exit_date = pd.NaT
                lag_days = np.nan
                peak_to_exit = np.nan
                before_trough = False
                reentry_date = pd.NaT
            else:
                exit_date = exit_row["exit_date"]
                lag_days = (exit_date - peak).days
                peak_to_exit = float(df.at[exit_date, "qqq"] / df.at[peak, "qqq"] - 1.0)
                before_trough = bool(exit_date <= trough)
                reentry_date = exit_row["reentry_date"]
            event_path = run.path.loc[peak:trough, "value"]
            strategy_peak_to_trough = float(event_path.iloc[-1] / event_path.iloc[0] - 1.0)
            rows.append(
                {
                    "event": event,
                    "strategy": run.label,
                    "peak_date": peak,
                    "trough_date": trough,
                    "qqq_peak_to_trough": qqq_loss,
                    "first_exit_date": first_exit_date,
                    "calendar_days_peak_to_first_exit": first_exit_lag,
                    "exit_date": exit_date,
                    "calendar_days_peak_to_exit": lag_days,
                    "qqq_peak_to_exit": peak_to_exit,
                    "exit_before_trough": before_trough,
                    "reentry_date": reentry_date,
                    "strategy_peak_to_trough": strategy_peak_to_trough,
                }
            )
    return pd.DataFrame(rows)


def current_signal(df: pd.DataFrame, frequency: str, lookback: int, label: str) -> dict:
    schedule = build_schedule(df, frequency, lookback)
    effective = schedule.loc[schedule.index <= df.index[-1]].iloc[-1]
    date = effective["observation_date"]
    price = float(effective["signal_price"])
    average = float(effective["sma"])
    return {
        "strategy": label,
        "observation_date": date.date().isoformat(),
        "execution_date": effective["execution_date"].date().isoformat(),
        "signal_price": price,
        "sma": average,
        "distance": price / average - 1.0,
        "above": price >= average,
        "effective_as_of": df.index[-1].date().isoformat(),
    }


def run_study(
    end: str | None,
    output_dir: Path,
    risk_on_weight: float = 0.75,
    transaction_cost_bps: float = 10.0,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    df, _ = build_master(end=end)
    df = df.dropna(subset=["qqq", "tbill"])
    end_date = df.index[-1].date().isoformat()
    start = "2000-01-01"

    runs = [
        simulate(
            df,
            start,
            end_date,
            frequency,
            lookback,
            label,
            risk_on_weight,
            transaction_cost_bps,
        )
        for label, (frequency, lookback) in PRIMARY_RULES.items()
    ]
    no_trend = simulate_no_trend(df, start, end_date, risk_on_weight)

    summary_rows = [no_trend_metrics(no_trend)] + [performance_metrics(run) for run in runs]
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "strategy_metrics.csv", index=False)

    episodes = pd.concat([episode_table(run) for run in runs], ignore_index=True)
    episodes.to_csv(output_dir / "risk_off_episodes.csv", index=False)
    pd.DataFrame([episode_summary(run) for run in runs]).to_csv(
        output_dir / "episode_summary.csv", index=False
    )

    crashes = crash_table(df, runs)
    crashes.to_csv(output_dir / "crash_response.csv", index=False)

    # QQQ starts in March 1999.  March 1, 2000 is the first common execution
    # date with twelve complete month-end observations, so every parameter in
    # the sensitivity grid uses this same capital-start date.
    sensitivity_start = "2000-03-01"
    sensitivity_rows = []
    grids = {
        "monthly": range(8, 13),
        "weekly": range(36, 45),
        "daily": range(180, 221, 5),
    }
    for frequency, lookbacks in grids.items():
        for lookback in lookbacks:
            label = f"{frequency.title()} {lookback}"
            run = simulate(
                df,
                sensitivity_start,
                end_date,
                frequency,
                lookback,
                label,
                risk_on_weight,
                transaction_cost_bps,
            )
            sensitivity_rows.append(performance_metrics(run))
    sensitivity = pd.DataFrame(sensitivity_rows)
    sensitivity.to_csv(output_dir / "parameter_sensitivity.csv", index=False)

    parameter_era_rows = []
    for era_start in ["2000-03-01", "2005-01-01", "2010-01-01", "2015-01-01", "2020-01-01"]:
        for frequency, lookbacks in grids.items():
            for lookback in lookbacks:
                label = f"{frequency.title()} {lookback}"
                run = simulate(
                    df,
                    era_start,
                    end_date,
                    frequency,
                    lookback,
                    label,
                    risk_on_weight,
                    transaction_cost_bps,
                )
                row = performance_metrics(run)
                row["era_start"] = era_start[:4]
                parameter_era_rows.append(row)
    parameter_era = pd.DataFrame(parameter_era_rows)
    parameter_era.to_csv(output_dir / "parameter_era_metrics.csv", index=False)
    monthly_10 = parameter_era[
        (parameter_era["frequency"] == "monthly")
        & (parameter_era["lookback"] == 10)
    ][["era_start", "cagr", "max_drawdown", "calmar"]].rename(
        columns={
            "cagr": "monthly_10_cagr",
            "max_drawdown": "monthly_10_max_drawdown",
            "calmar": "monthly_10_calmar",
        }
    )
    compared = parameter_era.merge(monthly_10, on="era_start", how="left")
    stability_rows = []
    for (frequency, lookback), group in compared.groupby(["frequency", "lookback"]):
        stability_rows.append(
            {
                "frequency": frequency,
                "lookback": lookback,
                "era_count": len(group),
                "median_cagr": float(group["cagr"].median()),
                "minimum_cagr": float(group["cagr"].min()),
                "maximum_cagr": float(group["cagr"].max()),
                "median_max_drawdown": float(group["max_drawdown"].median()),
                "worst_max_drawdown": float(group["max_drawdown"].min()),
                "median_calmar": float(group["calmar"].median()),
                "minimum_calmar": float(group["calmar"].min()),
                "cagr_wins_vs_monthly_10": int(
                    (group["cagr"] > group["monthly_10_cagr"]).sum()
                ),
                "drawdown_wins_vs_monthly_10": int(
                    (group["max_drawdown"] > group["monthly_10_max_drawdown"]).sum()
                ),
                "calmar_wins_vs_monthly_10": int(
                    (group["calmar"] > group["monthly_10_calmar"]).sum()
                ),
            }
        )
    pd.DataFrame(stability_rows).to_csv(
        output_dir / "parameter_stability_summary.csv", index=False
    )

    era_rows = []
    for era_start in ["2000-01-01", "2005-01-01", "2010-01-01", "2015-01-01", "2020-01-01"]:
        baseline = simulate_no_trend(df, era_start, end_date, risk_on_weight)
        baseline_row = no_trend_metrics(baseline)
        baseline_row["era_start"] = era_start[:4]
        era_rows.append(baseline_row)
        for label, (frequency, lookback) in PRIMARY_RULES.items():
            run = simulate(
                df,
                era_start,
                end_date,
                frequency,
                lookback,
                label,
                risk_on_weight,
                transaction_cost_bps,
            )
            row = performance_metrics(run)
            row["era_start"] = era_start[:4]
            era_rows.append(row)
    pd.DataFrame(era_rows).to_csv(output_dir / "era_metrics.csv", index=False)

    period_rows = []
    fixed_periods = {
        "2000–2009": ("2000-03-01", "2009-12-31"),
        "2010–2019": ("2010-01-01", "2019-12-31"),
        "2020–2026": ("2020-01-01", end_date),
    }
    period_rules = {
        "Monthly 10M": ("monthly", 10),
        "Weekly 37W": ("weekly", 37),
        "Weekly 40W": ("weekly", 40),
        "Daily 180D": ("daily", 180),
        "Daily 195D": ("daily", 195),
        "Daily 200D": ("daily", 200),
        "Daily 205D": ("daily", 205),
        "Daily 210D": ("daily", 210),
        "Daily 220D": ("daily", 220),
    }
    for period, (period_start, period_end) in fixed_periods.items():
        for label, (frequency, lookback) in period_rules.items():
            run = simulate(
                df,
                period_start,
                period_end,
                frequency,
                lookback,
                label,
                risk_on_weight,
                transaction_cost_bps,
            )
            row = performance_metrics(run)
            row["period"] = period
            period_rows.append(row)
    pd.DataFrame(period_rows).to_csv(output_dir / "fixed_period_metrics.csv", index=False)

    cost_rows = []
    for cost_bps in [0.0, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0]:
        for label, (frequency, lookback) in PRIMARY_RULES.items():
            run = simulate(
                df,
                start,
                end_date,
                frequency,
                lookback,
                label,
                risk_on_weight,
                cost_bps,
            )
            row = performance_metrics(run)
            row["transaction_cost_bps"] = cost_bps
            cost_rows.append(row)
    pd.DataFrame(cost_rows).to_csv(output_dir / "cost_sensitivity.csv", index=False)

    curve_rows = []
    for date in no_trend.index:
        curve_rows.append(
            {
                "date": date,
                "strategy": "No trend 75/25",
                "wealth_index": float(no_trend.at[date, "value"] / no_trend.iloc[0]["value"]),
                "drawdown": float(
                    no_trend.at[date, "value"]
                    / no_trend.loc[:date, "value"].max()
                    - 1.0
                ),
                "equity_weight": float(no_trend.at[date, "equity_weight"]),
            }
        )
    for run in runs:
        rolling_peak = run.path["value"].cummax()
        for date, row in run.path.iterrows():
            curve_rows.append(
                {
                    "date": date,
                    "strategy": run.label,
                    "wealth_index": float(row["value"] / run.path["value"].iloc[0]),
                    "drawdown": float(row["value"] / rolling_peak.loc[date] - 1.0),
                    "equity_weight": float(row["equity_weight"]),
                }
            )
    pd.DataFrame(curve_rows).to_csv(output_dir / "daily_curves.csv", index=False)

    current = pd.DataFrame(
        [
            current_signal(df, frequency, lookback, label)
            for label, (frequency, lookback) in PRIMARY_RULES.items()
        ]
    )
    current.to_csv(output_dir / "current_signals.csv", index=False)

    existing = ten_month_trend_entry_mix(
        df,
        start,
        end_date,
        risk_on_weight=risk_on_weight,
        transaction_cost_bps=transaction_cost_bps,
    )
    monthly = runs[0].path["value"]
    overlap = monthly.index.intersection(existing.values.index)
    parity_error = float(
        ((monthly.loc[overlap] - existing.values.loc[overlap]).abs()
         / existing.values.loc[overlap]).max()
    )

    quality_checks = [
        {
            "check": "QQQ index unique and increasing",
            "passed": bool(df.index.is_unique and df.index.is_monotonic_increasing),
            "value": len(df),
        },
        {
            "check": "No missing QQQ or T-bill rows",
            "passed": bool(df[["qqq", "tbill"]].notna().all().all()),
            "value": int(df[["qqq", "tbill"]].isna().sum().sum()),
        },
        {
            "check": "Monthly engine parity max relative error < 1e-10",
            "passed": parity_error < 1e-10,
            "value": parity_error,
        },
        {
            "check": "All signals execute after observation",
            "passed": all(
                bool((run.schedule["observation_date"] < run.schedule["execution_date"]).all())
                for run in runs
            ),
            "value": 0,
        },
        {
            "check": "All portfolio weights remain within bounds",
            "passed": all(
                bool(run.path["equity_weight"].between(0, 1).all()) for run in runs
            ),
            "value": 0,
        },
    ]
    quality = pd.DataFrame(quality_checks)
    quality.to_csv(output_dir / "data_quality_checks.csv", index=False)
    if not quality["passed"].all():
        raise AssertionError(quality.loc[~quality["passed"]].to_dict("records"))

    manifest = {
        "as_of": end_date,
        "data_start": df.index[0].date().isoformat(),
        "backtest_start": summary.iloc[0]["start"],
        "risk_on_weight": risk_on_weight,
        "transaction_cost_bps": transaction_cost_bps,
        "execution": "signal at close, trade at next trading-day close",
        "cash_return": "DGS3MO annual yield, forward-filled and compounded over 252 trading days",
        "primary_rules": {
            label: {"frequency": frequency, "lookback": lookback}
            for label, (frequency, lookback) in PRIMARY_RULES.items()
        },
        "files": [
            "strategy_metrics.csv",
            "risk_off_episodes.csv",
            "episode_summary.csv",
            "crash_response.csv",
            "parameter_sensitivity.csv",
            "parameter_era_metrics.csv",
            "parameter_stability_summary.csv",
            "era_metrics.csv",
            "fixed_period_metrics.csv",
            "cost_sensitivity.csv",
            "daily_curves.csv",
            "current_signals.csv",
            "data_quality_checks.csv",
        ],
        "code": "backtest/trend_frequency_research.py",
    }
    (output_dir / "research_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    display = summary.copy()
    for column in [
        "cagr",
        "max_drawdown",
        "annualized_volatility",
        "risk_on_share",
        "average_equity_weight",
        "annual_turnover",
        "cost_pct_initial",
    ]:
        display[column] = (display[column] * 100).round(2)
    display["terminal"] = display["terminal"].round(0)
    display["calmar"] = display["calmar"].round(3)
    print(display.to_string(index=False))
    print("\nCurrent signals")
    print(current.to_string(index=False))
    print("\nEpisode summary")
    print(pd.DataFrame([episode_summary(run) for run in runs]).to_string(index=False))
    print(f"\nOutputs: {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--end", default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--risk-on-weight", type=float, default=0.75)
    parser.add_argument("--cost-bps", type=float, default=10.0)
    args = parser.parse_args()
    run_study(args.end, args.output, args.risk_on_weight, args.cost_bps)


if __name__ == "__main__":
    main()

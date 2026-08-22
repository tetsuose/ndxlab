"""Research alternative monthly observation dates for the 10-month QQQ SMA rule.

The portfolio contract is the same as the public strategy page:

* observe QQQ adjusted close at a pre-defined monthly anchor;
* compare it with the mean of the latest 10 anchor observations;
* execute a changed signal at the next trading-day close;
* enter or re-enter at the selected risk-on weight (75% by default);
* do not rebalance while risk-on, and move the QQQ sleeve to cash when risk-off;
* charge one-way turnover costs and accrue the cash sleeve at the 3M T-bill yield.

This study separates mechanism-based dates (turn of month, option-expiration
Friday, and Nasdaq-100 quarterly rebalance timing) from a wider date sweep.
The wider sweep is diagnostic and must not be treated as an optimized rule.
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


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = ROOT / "results" / "monthly_anchor"
COMMON_START = "2000-02-01"
RISK_ON_WEIGHT = 0.75
TRANSACTION_COST_BPS = 10.0
CRASH_WINDOWS = {
    "Dot-com bear": ("2000-01-01", "2002-12-31"),
    "Global financial crisis": ("2007-01-01", "2009-12-31"),
    "COVID crash": ("2020-01-01", "2020-06-30"),
    "2022 rate shock": ("2021-11-01", "2023-03-31"),
}


@dataclass(frozen=True)
class AnchorSpec:
    label: str
    kind: str
    n: int = 1
    mechanism: str = "calendar sweep"
    primary: bool = False


@dataclass
class AnchorRun:
    spec: AnchorSpec
    path: pd.DataFrame
    actions: pd.DataFrame
    schedule: pd.DataFrame


PRIMARY_SPECS = [
    AnchorSpec(
        "Month-end",
        "end",
        1,
        "Original research convention; fund reporting and month-end flow",
        True,
    ),
    AnchorSpec(
        "1st trading day",
        "start",
        1,
        "Turn-of-month window",
        True,
    ),
    AnchorSpec(
        "3rd trading day",
        "start",
        3,
        "Turn-of-month window",
        True,
    ),
    AnchorSpec(
        "5th trading day",
        "start",
        5,
        "Post turn-of-month confirmation",
        True,
    ),
    AnchorSpec(
        "Third Friday",
        "friday",
        3,
        "Monthly option-expiration proxy",
        True,
    ),
    AnchorSpec(
        "Last Friday",
        "friday",
        -1,
        "Late-month date without forcing the final session",
        True,
    ),
    AnchorSpec(
        "5th-last trading day",
        "end",
        5,
        "Pre-month-end signal",
        True,
    ),
    AnchorSpec(
        "Quarter hybrid: third Friday",
        "quarter_friday",
        3,
        "Nasdaq-100 quarterly rebalance week; month-end otherwise",
        True,
    ),
    AnchorSpec(
        "Quarter hybrid: 5th-last",
        "quarter_end",
        5,
        "Avoid the final five sessions in quarter-end months",
        True,
    ),
]


def all_specs() -> list[AnchorSpec]:
    """Return mechanism candidates plus a wider, explicitly diagnostic sweep."""
    specs = list(PRIMARY_SPECS)
    existing = {(item.kind, item.n) for item in specs if item.kind in {"start", "end", "friday"}}
    for n in range(1, 16):
        if ("start", n) not in existing:
            specs.append(AnchorSpec(f"{n}th trading day", "start", n))
    for n in range(1, 11):
        if ("end", n) not in existing:
            specs.append(AnchorSpec(f"{n}th-last trading day", "end", n))
    if ("friday", 1) not in existing:
        specs.append(AnchorSpec("First Friday", "friday", 1, "Calendar sweep"))
    return specs


def _select_anchor(dates: pd.DatetimeIndex, spec: AnchorSpec) -> pd.Timestamp:
    if spec.kind == "start":
        return dates[min(spec.n - 1, len(dates) - 1)]
    if spec.kind == "end":
        return dates[max(0, len(dates) - spec.n)]
    if spec.kind == "friday":
        fridays = dates[dates.weekday == 4]
        if len(fridays) == 0:
            return dates[-1]
        return fridays[min(spec.n - 1, len(fridays) - 1)] if spec.n > 0 else fridays[-1]
    if spec.kind == "quarter_friday":
        if dates[0].month not in {3, 6, 9, 12}:
            return dates[-1]
        fridays = dates[dates.weekday == 4]
        return fridays[min(spec.n - 1, len(fridays) - 1)]
    if spec.kind == "quarter_end":
        if dates[0].month not in {3, 6, 9, 12}:
            return dates[-1]
        return dates[max(0, len(dates) - spec.n)]
    raise ValueError(f"Unsupported anchor kind: {spec.kind}")


def anchor_observations(price: pd.Series, spec: AnchorSpec) -> pd.Series:
    price = price.dropna().sort_index()
    selected = []
    for _, group in price.groupby(price.index.to_period("M")):
        date = _select_anchor(group.index, spec)
        selected.append((date, float(price.loc[date])))
    return pd.Series(dict(selected), name="price").sort_index()


def build_schedule(df: pd.DataFrame, spec: AnchorSpec, lookback: int = 10) -> pd.DataFrame:
    obs = anchor_observations(df["qqq"], spec)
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
        raise AssertionError(f"Duplicate execution date for {spec.label}")
    if not (frame["observation_date"] < frame["execution_date"]).all():
        raise AssertionError("Signal observation must precede execution")
    return frame.set_index("execution_date", drop=False)


def simulate(
    df: pd.DataFrame,
    spec: AnchorSpec,
    start: str,
    end: str,
    risk_on_weight: float = RISK_ON_WEIGHT,
    transaction_cost_bps: float = TRANSACTION_COST_BPS,
    budget: float = 100_000.0,
) -> AnchorRun:
    schedule = build_schedule(df, spec)
    idx = df.index[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]
    if idx.empty:
        raise ValueError("No trading dates in interval")
    first_day = idx[0]
    prior = schedule.loc[schedule.index <= first_day]
    if prior.empty:
        raise ValueError(f"No {spec.label} signal available by {first_day.date()}")

    initial = prior.iloc[-1]
    signal_on = bool(initial["above"])
    initial_weight = risk_on_weight if signal_on else 0.0
    first_price = float(df.at[first_day, "qqq"])
    qqq_shares = initial_weight * budget / first_price
    cash = (1.0 - initial_weight) * budget
    previous_signal = signal_on
    actions = [
        {
            "anchor": spec.label,
            "action": "initial_entry" if signal_on else "initial_cash",
            "execution_date": first_day,
            "observation_date": initial["observation_date"],
            "signal_price": float(initial["signal_price"]),
            "sma": float(initial["sma"]),
            "distance": float(initial["distance"]),
            "target_weight": initial_weight,
            "turnover": 0.0,
            "cost": 0.0,
        }
    ]

    values: list[float] = []
    weights: list[float] = []
    states: list[bool] = []
    cumulative_costs: list[float] = []
    cumulative_cost = 0.0
    updates = schedule.loc[(schedule.index > first_day) & (schedule.index <= idx[-1])]
    update_map = {date: row for date, row in updates.iterrows()}

    for date in idx:
        if date != first_day:
            cash *= (1.0 + float(df.at[date, "tbill"])) ** (1.0 / 252.0)
        price = float(df.at[date, "qqq"])
        row = update_map.get(date)
        if row is not None:
            new_signal = bool(row["above"])
            if new_signal != previous_signal:
                gross_value = qqq_shares * price + cash
                current_weight = qqq_shares * price / gross_value if gross_value else 0.0
                target_weight = risk_on_weight if new_signal else 0.0
                turnover = abs(target_weight - current_weight)
                cost = gross_value * turnover * transaction_cost_bps / 10_000.0
                net_value = gross_value - cost
                qqq_shares = target_weight * net_value / price
                cash = (1.0 - target_weight) * net_value
                cumulative_cost += cost
                actions.append(
                    {
                        "anchor": spec.label,
                        "action": "reentry" if new_signal else "exit",
                        "execution_date": date,
                        "observation_date": row["observation_date"],
                        "signal_price": float(row["signal_price"]),
                        "sma": float(row["sma"]),
                        "distance": float(row["distance"]),
                        "target_weight": target_weight,
                        "turnover": turnover,
                        "cost": cost,
                    }
                )
            previous_signal = new_signal

        value = qqq_shares * price + cash
        values.append(value)
        weights.append(qqq_shares * price / value if value else 0.0)
        states.append(previous_signal)
        cumulative_costs.append(cumulative_cost)

    path = pd.DataFrame(
        {
            "value": values,
            "equity_weight": weights,
            "risk_on": states,
            "cumulative_cost": cumulative_costs,
        },
        index=idx,
    )
    return AnchorRun(spec, path, pd.DataFrame(actions), schedule)


def _max_drawdown(values: pd.Series) -> float:
    return float((values / values.cummax() - 1.0).min())


def metrics(run: AnchorRun, budget: float = 100_000.0) -> dict:
    years = (run.path.index[-1] - run.path.index[0]).days / 365.25
    daily = run.path["value"].pct_change().dropna()
    cagr = (float(run.path["value"].iloc[-1]) / budget) ** (1.0 / years) - 1.0
    mdd = _max_drawdown(run.path["value"])
    transitions = run.actions[run.actions["action"].isin(["exit", "reentry"])]
    return {
        "anchor": run.spec.label,
        "kind": run.spec.kind,
        "n": run.spec.n,
        "mechanism": run.spec.mechanism,
        "primary": run.spec.primary,
        "start": run.path.index[0].date().isoformat(),
        "end": run.path.index[-1].date().isoformat(),
        "terminal": float(run.path["value"].iloc[-1]),
        "cagr": cagr,
        "max_drawdown": mdd,
        "calmar": cagr / abs(mdd) if mdd else np.nan,
        "annualized_volatility": float(daily.std(ddof=1) * math.sqrt(252)),
        "risk_on_share": float(run.path["risk_on"].mean()),
        "average_equity_weight": float(run.path["equity_weight"].mean()),
        "exits": int((run.actions["action"] == "exit").sum()),
        "annual_turnover": float(transitions["turnover"].sum() / years),
        "cost_pct_initial": float(transitions["cost"].sum() / budget),
    }


def _newey_west_tstat(values: pd.Series, lag: int = 5) -> float:
    x = values.dropna().astype(float).to_numpy()
    n = len(x)
    if n < 3:
        return np.nan
    centered = x - x.mean()
    variance = float(centered @ centered) / n
    for k in range(1, min(lag, n - 1) + 1):
        weight = 1.0 - k / (lag + 1.0)
        covariance = float(centered[k:] @ centered[:-k]) / n
        variance += 2.0 * weight * covariance
    standard_error = math.sqrt(max(variance, 0.0) / n)
    return float(x.mean() / standard_error) if standard_error else np.nan


def calendar_event_stats(qqq_file: Path, end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(qqq_file, parse_dates=["Date"], index_col="Date").sort_index()
    raw = raw.loc[:end]
    price = pd.to_numeric(raw["Adj Close"], errors="coerce")
    volume = pd.to_numeric(raw["Volume"], errors="coerce")
    frame = pd.DataFrame({"price": price, "volume": volume}).dropna(subset=["price"])
    frame["return"] = frame["price"].pct_change()
    frame["volume_ratio_20d"] = frame["volume"] / frame["volume"].rolling(20).median()
    periods = frame.index.to_period("M")
    frame["from_start"] = frame.groupby(periods).cumcount() + 1
    frame["from_end"] = frame.iloc[::-1].groupby(periods[::-1]).cumcount().iloc[::-1] + 1
    frame["friday_rank"] = np.nan
    frame["friday_reverse_rank"] = np.nan
    friday_mask = frame.index.weekday == 4
    frame.loc[friday_mask, "friday_rank"] = (
        frame.loc[friday_mask].groupby(frame.index[friday_mask].to_period("M")).cumcount() + 1
    )
    frame.loc[friday_mask, "friday_reverse_rank"] = (
        frame.loc[friday_mask]
        .iloc[::-1]
        .groupby(frame.index[friday_mask].to_period("M")[::-1])
        .cumcount()
        .iloc[::-1]
        + 1
    )

    rebalance_effective = pd.Series(False, index=frame.index)
    for period, group in frame.groupby(periods):
        if period.month not in {3, 6, 9, 12}:
            continue
        fridays = group.index[group.index.weekday == 4]
        if len(fridays) < 3:
            continue
        third_friday = fridays[2]
        pos = frame.index.searchsorted(third_friday, side="right")
        if pos < len(frame.index):
            rebalance_effective.iloc[pos] = True

    event_masks = {
        "1st trading day": frame["from_start"] == 1,
        "3rd trading day": frame["from_start"] == 3,
        "5th trading day": frame["from_start"] == 5,
        "Third Friday": frame["friday_rank"] == 3,
        "Last Friday": frame["friday_reverse_rank"] == 1,
        "5th-last trading day": frame["from_end"] == 5,
        "Month-end": frame["from_end"] == 1,
        "Quarter-end": (frame["from_end"] == 1) & frame.index.month.isin([3, 6, 9, 12]),
        "Nasdaq rebalance effective session": rebalance_effective,
    }
    years = (frame.index[-1] - frame.index[0]).days / 365.25
    rows = []
    for event, mask in event_masks.items():
        sample = frame.loc[mask & frame["return"].notna()]
        rows.append(
            {
                "event": event,
                "observations": len(sample),
                "events_per_year": len(sample) / years,
                "mean_daily_return": float(sample["return"].mean()),
                "median_daily_return": float(sample["return"].median()),
                "positive_share": float((sample["return"] > 0).mean()),
                "newey_west_tstat": _newey_west_tstat(sample["return"]),
                "mean_volume_ratio_20d": float(sample["volume_ratio_20d"].mean()),
            }
        )

    profile_rows = []
    for side, column, max_rank in [("start", "from_start", 15), ("end", "from_end", 10)]:
        for rank in range(1, max_rank + 1):
            sample = frame.loc[frame[column] == rank, "return"].dropna()
            profile_rows.append(
                {
                    "side": side,
                    "rank": rank,
                    "observations": len(sample),
                    "mean_daily_return": float(sample.mean()),
                    "positive_share": float((sample > 0).mean()),
                    "newey_west_tstat": _newey_west_tstat(sample),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(profile_rows)


def year_block_bootstrap(
    baseline: AnchorRun,
    candidates: list[AnchorRun],
    iterations: int = 2_000,
    seed: int = 20260806,
) -> pd.DataFrame:
    base_return = baseline.path["value"].pct_change().fillna(0.0)
    rng = np.random.default_rng(seed)
    rows = []
    for candidate in candidates:
        cand_return = candidate.path["value"].pct_change().fillna(0.0)
        aligned = pd.concat(
            [base_return.rename("baseline"), cand_return.rename("candidate")], axis=1
        ).dropna()
        year_blocks = [block[["baseline", "candidate"]].to_numpy() for _, block in aligned.groupby(aligned.index.year)]
        cagr_deltas = []
        mdd_deltas = []
        for _ in range(iterations):
            sampled = np.concatenate(
                [year_blocks[i] for i in rng.integers(0, len(year_blocks), len(year_blocks))]
            )
            base = np.cumprod(1.0 + sampled[:, 0])
            cand = np.cumprod(1.0 + sampled[:, 1])
            base_cagr = float(np.exp(np.log1p(sampled[:, 0]).mean() * 252) - 1.0)
            cand_cagr = float(np.exp(np.log1p(sampled[:, 1]).mean() * 252) - 1.0)
            base_mdd = float((base / np.maximum.accumulate(base) - 1.0).min())
            cand_mdd = float((cand / np.maximum.accumulate(cand) - 1.0).min())
            cagr_deltas.append(cand_cagr - base_cagr)
            mdd_deltas.append(cand_mdd - base_mdd)
        rows.append(
            {
                "anchor": candidate.spec.label,
                "iterations": iterations,
                "median_cagr_delta_vs_month_end": float(np.median(cagr_deltas)),
                "cagr_delta_p05": float(np.quantile(cagr_deltas, 0.05)),
                "cagr_delta_p95": float(np.quantile(cagr_deltas, 0.95)),
                "probability_cagr_better": float(np.mean(np.asarray(cagr_deltas) > 0)),
                "median_mdd_improvement_vs_month_end": float(np.median(mdd_deltas)),
                "mdd_improvement_p05": float(np.quantile(mdd_deltas, 0.05)),
                "mdd_improvement_p95": float(np.quantile(mdd_deltas, 0.95)),
                "probability_mdd_better": float(np.mean(np.asarray(mdd_deltas) > 0)),
            }
        )
    return pd.DataFrame(rows)


def crash_response(df: pd.DataFrame, runs: list[AnchorRun]) -> pd.DataFrame:
    rows = []
    for event, (window_start, window_end) in CRASH_WINDOWS.items():
        prices = df.loc[window_start:window_end, "qqq"]
        qqq_drawdown = prices / prices.cummax() - 1.0
        trough = qqq_drawdown.idxmin()
        peak = prices.loc[:trough].idxmax()
        for run in runs:
            transitions = run.actions[
                (run.actions["action"] == "exit")
                & (run.actions["execution_date"] >= peak)
                & (run.actions["execution_date"] <= trough)
            ]
            exit_date = transitions.iloc[0]["execution_date"] if len(transitions) else pd.NaT
            event_path = run.path.loc[peak:trough, "value"]
            rows.append(
                {
                    "event": event,
                    "anchor": run.spec.label,
                    "peak_date": peak,
                    "trough_date": trough,
                    "qqq_peak_to_trough": float(prices.loc[trough] / prices.loc[peak] - 1.0),
                    "exit_date": exit_date,
                    "calendar_days_peak_to_exit": (
                        int((exit_date - peak).days) if pd.notna(exit_date) else np.nan
                    ),
                    "qqq_peak_to_exit": (
                        float(df.at[exit_date, "qqq"] / df.at[peak, "qqq"] - 1.0)
                        if pd.notna(exit_date)
                        else np.nan
                    ),
                    "strategy_peak_to_trough": float(
                        event_path.iloc[-1] / event_path.iloc[0] - 1.0
                    ),
                }
            )
    return pd.DataFrame(rows)


def run_study(
    end: str | None = None,
    output_dir: Path = DEFAULT_OUTPUT,
    risk_on_weight: float = RISK_ON_WEIGHT,
    transaction_cost_bps: float = TRANSACTION_COST_BPS,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    df, _ = build_master(end=end)
    df = df.dropna(subset=["qqq", "tbill"])
    end_date = df.index[-1].date().isoformat()
    specs = all_specs()
    runs = {
        spec.label: simulate(
            df,
            spec,
            COMMON_START,
            end_date,
            risk_on_weight,
            transaction_cost_bps,
        )
        for spec in specs
    }

    metric_frame = pd.DataFrame([metrics(run) for run in runs.values()])
    metric_frame["cagr_rank"] = metric_frame["cagr"].rank(ascending=False, method="min")
    metric_frame["drawdown_rank"] = metric_frame["max_drawdown"].rank(ascending=False, method="min")
    metric_frame["calmar_rank"] = metric_frame["calmar"].rank(ascending=False, method="min")
    metric_frame.to_csv(output_dir / "anchor_metrics.csv", index=False)

    primary_labels = [spec.label for spec in PRIMARY_SPECS]
    curve_rows = []
    for label in primary_labels:
        run = runs[label]
        drawdown = run.path["value"] / run.path["value"].cummax() - 1.0
        for date, row in run.path.iterrows():
            curve_rows.append(
                {
                    "date": date,
                    "anchor": label,
                    "wealth_index": float(row["value"] / run.path["value"].iloc[0]),
                    "drawdown": float(drawdown.loc[date]),
                    "equity_weight": float(row["equity_weight"]),
                    "risk_on": bool(row["risk_on"]),
                }
            )
    pd.DataFrame(curve_rows).to_csv(output_dir / "primary_daily_curves.csv", index=False)

    era_rows = []
    era_starts = ["2000-02-01", "2005-01-01", "2010-01-01", "2015-01-01", "2020-01-01"]
    for era_start in era_starts:
        for spec in specs:
            row = metrics(
                simulate(
                    df,
                    spec,
                    era_start,
                    end_date,
                    risk_on_weight,
                    transaction_cost_bps,
                )
            )
            row["era_start"] = era_start[:4]
            era_rows.append(row)
    era_frame = pd.DataFrame(era_rows)
    for column, ascending in [("cagr", False), ("max_drawdown", False), ("calmar", False)]:
        era_frame[f"{column}_rank"] = era_frame.groupby("era_start")[column].rank(
            ascending=ascending, method="average"
        )
    era_frame.to_csv(output_dir / "era_metrics.csv", index=False)

    month_end = era_frame.loc[era_frame["anchor"] == "Month-end", [
        "era_start", "cagr", "max_drawdown", "calmar"
    ]].rename(columns={
        "cagr": "month_end_cagr",
        "max_drawdown": "month_end_max_drawdown",
        "calmar": "month_end_calmar",
    })
    compared = era_frame.merge(month_end, on="era_start", how="left")
    stability_rows = []
    for label, group in compared.groupby("anchor"):
        stability_rows.append(
            {
                "anchor": label,
                "primary": bool(group["primary"].iloc[0]),
                "median_cagr": float(group["cagr"].median()),
                "minimum_cagr": float(group["cagr"].min()),
                "median_max_drawdown": float(group["max_drawdown"].median()),
                "worst_max_drawdown": float(group["max_drawdown"].min()),
                "median_calmar": float(group["calmar"].median()),
                "minimum_calmar": float(group["calmar"].min()),
                "median_cagr_rank": float(group["cagr_rank"].median()),
                "median_drawdown_rank": float(group["max_drawdown_rank"].median()),
                "median_calmar_rank": float(group["calmar_rank"].median()),
                "cagr_wins_vs_month_end": int((group["cagr"] > group["month_end_cagr"]).sum()),
                "drawdown_wins_vs_month_end": int((group["max_drawdown"] > group["month_end_max_drawdown"]).sum()),
                "calmar_wins_vs_month_end": int((group["calmar"] > group["month_end_calmar"]).sum()),
            }
        )
    stability = pd.DataFrame(stability_rows)
    stability["median_rank_average"] = stability[[
        "median_cagr_rank", "median_drawdown_rank", "median_calmar_rank"
    ]].mean(axis=1)
    stability.to_csv(output_dir / "anchor_stability.csv", index=False)

    fixed_rows = []
    periods = {
        "2000-2009": ("2000-02-01", "2009-12-31"),
        "2010-2019": ("2010-01-01", "2019-12-31"),
        "2020-2026": ("2020-01-01", end_date),
    }
    for period, (period_start, period_end) in periods.items():
        for spec in PRIMARY_SPECS:
            row = metrics(
                simulate(
                    df,
                    spec,
                    period_start,
                    period_end,
                    risk_on_weight,
                    transaction_cost_bps,
                )
            )
            row["period"] = period
            fixed_rows.append(row)
    pd.DataFrame(fixed_rows).to_csv(output_dir / "fixed_period_metrics.csv", index=False)

    cost_rows = []
    cost_labels = ["Month-end", "3rd trading day", "Third Friday", "5th-last trading day"]
    for cost in [0.0, 1.0, 5.0, 10.0, 25.0, 50.0]:
        for label in cost_labels:
            row = metrics(
                simulate(df, runs[label].spec, COMMON_START, end_date, risk_on_weight, cost)
            )
            row["transaction_cost_bps"] = cost
            cost_rows.append(row)
    pd.DataFrame(cost_rows).to_csv(output_dir / "cost_sensitivity.csv", index=False)

    event_stats, day_profile = calendar_event_stats(ROOT / "data" / "yahoo_qqq.csv", end_date)
    event_stats.to_csv(output_dir / "calendar_event_stats.csv", index=False)
    day_profile.to_csv(output_dir / "calendar_day_profile.csv", index=False)

    bootstrap_labels = [
        "1st trading day",
        "3rd trading day",
        "5th trading day",
        "Third Friday",
        "Last Friday",
        "5th-last trading day",
        "Quarter hybrid: third Friday",
    ]
    bootstrap = year_block_bootstrap(
        runs["Month-end"], [runs[label] for label in bootstrap_labels]
    )
    bootstrap.to_csv(output_dir / "year_block_bootstrap.csv", index=False)

    crashes = crash_response(df, [runs[label] for label in primary_labels])
    crashes.to_csv(output_dir / "crash_response.csv", index=False)

    # Independent parity check against the existing monthly-frequency engine.
    from trend_frequency_research import simulate as simulate_frequency

    reference_month_end = simulate_frequency(
        df,
        COMMON_START,
        end_date,
        "monthly",
        10,
        "Monthly 10M reference",
        risk_on_weight,
        transaction_cost_bps,
    )
    overlap = runs["Month-end"].path.index.intersection(reference_month_end.path.index)
    parity_error = float(
        (
            (
                runs["Month-end"].path.loc[overlap, "value"]
                - reference_month_end.path.loc[overlap, "value"]
            ).abs()
            / reference_month_end.path.loc[overlap, "value"]
        ).max()
    )

    quality = pd.DataFrame(
        [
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
                "check": "All signal observations precede execution",
                "passed": all(
                    bool((run.schedule["observation_date"] < run.schedule["execution_date"]).all())
                    for run in runs.values()
                ),
                "value": 0,
            },
            {
                "check": "Month-end engine parity max relative error < 1e-10",
                "passed": parity_error < 1e-10,
                "value": parity_error,
            },
            {
                "check": "All portfolio weights remain within bounds",
                "passed": all(run.path["equity_weight"].between(0, 1).all() for run in runs.values()),
                "value": 0,
            },
            {
                "check": "Every era has every candidate",
                "passed": bool(era_frame.groupby("era_start")["anchor"].nunique().eq(len(specs)).all()),
                "value": int(era_frame["anchor"].nunique()),
            },
        ]
    )
    quality.to_csv(output_dir / "data_quality_checks.csv", index=False)
    if not quality["passed"].all():
        raise AssertionError(quality.loc[~quality["passed"]].to_dict("records"))

    ranked = metric_frame.sort_values(["calmar", "cagr"], ascending=False)
    primary_metrics = metric_frame.loc[metric_frame["primary"]].sort_values("calmar", ascending=False)
    stable_primary = stability.loc[stability["primary"]].sort_values("median_rank_average")
    summary = {
        "as_of": end_date,
        "backtest_start": COMMON_START,
        "risk_on_weight": risk_on_weight,
        "transaction_cost_bps": transaction_cost_bps,
        "candidate_count": len(specs),
        "primary_candidate_count": len(PRIMARY_SPECS),
        "month_end": metric_frame.loc[metric_frame["anchor"] == "Month-end"].iloc[0].to_dict(),
        "best_full_sample_calmar": ranked.iloc[0].to_dict(),
        "best_primary_full_sample_calmar": primary_metrics.iloc[0].to_dict(),
        "best_primary_stability": stable_primary.iloc[0].to_dict(),
        "calendar_events": event_stats.to_dict("records"),
        "bootstrap": bootstrap.to_dict("records"),
        "crash_response": crashes.to_dict("records"),
        "notes": [
            "The date sweep is diagnostic and creates multiple-testing risk.",
            "Quarter hybrids use third-Friday/late-month proxies, not historical constituent trade files.",
            "Earnings dates are excluded because a fixed monthly date cannot represent dispersed constituent announcements.",
        ],
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    manifest = {
        "as_of": end_date,
        "data_start": df.index[0].date().isoformat(),
        "backtest_start": COMMON_START,
        "execution": "signal at anchor close, trade at next trading-day close",
        "cash_return": "DGS3MO annual yield, forward-filled and compounded over 252 trading days",
        "risk_on_weight": risk_on_weight,
        "transaction_cost_bps": transaction_cost_bps,
        "code": "backtest/monthly_anchor_research.py",
        "files": sorted(path.name for path in output_dir.glob("*.csv")) + ["summary.json"],
    }
    (output_dir / "research_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(
        primary_metrics[[
            "anchor", "cagr", "max_drawdown", "calmar", "exits", "annual_turnover"
        ]].to_string(index=False)
    )
    print(f"\nFull-sample best Calmar: {ranked.iloc[0]['anchor']}")
    print(f"Stability-ranked primary: {stable_primary.iloc[0]['anchor']}")
    print(f"Outputs: {output_dir}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--end", default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--risk-on-weight", type=float, default=RISK_ON_WEIGHT)
    parser.add_argument("--cost-bps", type=float, default=TRANSACTION_COST_BPS)
    args = parser.parse_args()
    run_study(args.end, args.output, args.risk_on_weight, args.cost_bps)


if __name__ == "__main__":
    main()

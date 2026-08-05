"""Literature-informed, no-look-ahead U.S. equity crash-signal backtest.

The model is intentionally simple and pre-specified. It combines six monthly
signals that represent different information channels:

1. price trend (10-month moving average),
2. realized volatility regime,
3. corporate-credit spread level and direction,
4. yield-curve inversion / post-inversion re-steepening,
5. unemployment deterioration,
6. CAPE valuation vulnerability.

The signal observed in month ``t`` determines the equity weight in month
``t+1``. NBER recession dates are retained only for chart annotation and never
enter the strategy. All distribution thresholds are expanding and shifted, so
the current observation cannot influence its own threshold.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "crash_signal"
RESULT_DIR = ROOT / "results" / "crash_signal"
FIGURE_DIR = RESULT_DIR / "figures"

PALETTE = {
    "ink": "#18212b",
    "blue": "#356a92",
    "gold": "#c89736",
    "orange": "#c66a32",
    "olive": "#667c45",
    "pink": "#a85d72",
    "grey": "#8a949e",
    "light_grey": "#d8dde3",
}


@dataclass(frozen=True)
class SignalParameters:
    trend_months: int = 10
    volatility_months: int = 12
    volatility_quantile: float = 0.75
    credit_quantile: float = 0.75
    credit_change_months: int = 3
    curve_lookback_months: int = 12
    curve_resteepen_pp: float = 0.50
    labor_threshold_pp: float = 0.30
    cape_quantile: float = 0.80
    expanding_min_months: int = 120
    transaction_cost_bps: float = 10.0


FACTOR_WEIGHTS = {
    "trend_risk": 2,
    "credit_risk": 2,
    "volatility_risk": 1,
    "curve_risk": 1,
    "labor_risk": 1,
    "valuation_risk": 1,
}

TREND_LOOKBACKS = tuple(range(8, 13))
TREND_ERAS = {
    "1964–1989": ("1964-01-01", "1989-12-31"),
    "1990–2009": ("1990-01-01", "2009-12-31"),
    "2010–2026": ("2010-01-01", "2026-06-30"),
}


def _month_end(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return index.to_period("M").to_timestamp("M")


def _load_csv(path: Path, value_column: str | None = None) -> pd.DataFrame | pd.Series:
    frame = pd.read_csv(path, parse_dates=["date"], index_col="date")
    frame.index = _month_end(pd.DatetimeIndex(frame.index))
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    if value_column is None:
        return frame
    series = pd.to_numeric(frame[value_column], errors="coerce")
    series.name = value_column
    return series


def load_monthly_dataset() -> tuple[pd.DataFrame, dict]:
    """Join raw inputs to the Fama-French monthly market-return calendar."""
    ff = _load_csv(DATA_DIR / "fama_french_factors_monthly.csv")
    assert isinstance(ff, pd.DataFrame)
    frame = ff.copy()
    frame["market_return"] = frame["Mkt-RF"] + frame["RF"]
    frame["rf_return"] = frame["RF"]

    for series in ["BAA10YM", "GS10", "TB3MS", "UNRATE", "USREC"]:
        data = _load_csv(DATA_DIR / f"fred_{series}.csv", series)
        assert isinstance(data, pd.Series)
        frame = frame.join(data, how="left")

    nfci = _load_csv(DATA_DIR / "fred_NFCI.csv", "NFCI")
    assert isinstance(nfci, pd.Series)
    nfci_monthly = nfci.resample("ME").last().rename("NFCI")
    frame = frame.join(nfci_monthly, how="left")

    cape = _load_csv(DATA_DIR / "shiller_cape_monthly.csv", "CAPE")
    assert isinstance(cape, pd.Series)
    frame = frame.join(cape, how="left")

    numeric_columns = [
        "Mkt-RF",
        "RF",
        "market_return",
        "rf_return",
        "BAA10YM",
        "GS10",
        "TB3MS",
        "UNRATE",
        "USREC",
        "NFCI",
        "CAPE",
    ]
    frame[numeric_columns] = frame[numeric_columns].apply(pd.to_numeric, errors="coerce")
    frame["UNRATE_imputed"] = frame["UNRATE"].isna() & frame["UNRATE"].shift(1).notna()
    # A one-month FRED gap would otherwise poison 14 months of rolling labor
    # features. Carry the last published observation for at most one month and
    # retain an explicit audit flag for the imputation.
    frame["UNRATE"] = frame["UNRATE"].ffill(limit=1)
    frame[["USREC", "NFCI", "CAPE"]] = frame[["USREC", "NFCI", "CAPE"]].ffill(limit=1)
    frame["market_index"] = (1.0 + frame["market_return"]).cumprod()
    frame["curve_10y_3m"] = frame["GS10"] - frame["TB3MS"]

    manifest = json.loads((DATA_DIR / "source_manifest.json").read_text(encoding="utf-8"))
    return frame, manifest


def expanding_prior_quantile(
    series: pd.Series, quantile: float, min_periods: int
) -> pd.Series:
    """Quantile using observations strictly before the current row."""
    return series.expanding(min_periods=min_periods).quantile(quantile).shift(1)


def _weights_from_factor_flags(
    signals: pd.DataFrame, excluded_factor: str | None = None
) -> tuple[pd.Series, pd.Series]:
    score = pd.Series(0.0, index=signals.index, name="risk_score")
    for factor, points in FACTOR_WEIGHTS.items():
        if factor == excluded_factor:
            continue
        score = score + signals[factor].astype(float) * points

    equity_weight = pd.Series(1.0, index=signals.index, name="signal_equity_weight")
    equity_weight.loc[(score >= 2) & (score <= 3)] = 0.75
    equity_weight.loc[(score >= 4) & (score <= 5)] = 0.50
    equity_weight.loc[score >= 6] = 0.25

    trend_active = signals["trend_risk"] if excluded_factor != "trend_risk" else False
    credit_active = signals["credit_risk"] if excluded_factor != "credit_risk" else False

    # Structural warnings cannot independently force a deep de-risking action.
    confirmation = trend_active | credit_active
    equity_weight.loc[~confirmation] = equity_weight.loc[~confirmation].clip(lower=0.75)

    # The 25% equity state requires both price and credit confirmation.
    double_confirmation = trend_active & credit_active
    equity_weight.loc[~double_confirmation] = equity_weight.loc[
        ~double_confirmation
    ].clip(lower=0.50)
    return score, equity_weight


def construct_signals(
    base: pd.DataFrame, parameters: SignalParameters
) -> pd.DataFrame:
    signals = base.copy()

    signals["trend_average"] = signals["market_index"].rolling(
        parameters.trend_months, min_periods=parameters.trend_months
    ).mean()
    signals["trend_risk"] = signals["market_index"] < signals["trend_average"]

    signals["realized_volatility"] = (
        signals["market_return"]
        .rolling(parameters.volatility_months, min_periods=parameters.volatility_months)
        .std(ddof=1)
        * math.sqrt(12)
    )
    signals["volatility_threshold"] = expanding_prior_quantile(
        signals["realized_volatility"],
        parameters.volatility_quantile,
        parameters.expanding_min_months,
    )
    signals["volatility_risk"] = (
        signals["realized_volatility"] > signals["volatility_threshold"]
    )

    signals["credit_threshold"] = expanding_prior_quantile(
        signals["BAA10YM"], parameters.credit_quantile, parameters.expanding_min_months
    )
    signals["credit_change"] = signals["BAA10YM"].diff(parameters.credit_change_months)
    signals["credit_risk"] = (
        (signals["BAA10YM"] > signals["credit_threshold"])
        & (signals["credit_change"] > 0)
    )

    curve_minimum = signals["curve_10y_3m"].rolling(
        parameters.curve_lookback_months,
        min_periods=parameters.curve_lookback_months,
    ).min()
    signals["curve_risk"] = (signals["curve_10y_3m"] < 0) | (
        (curve_minimum < 0)
        & (
            signals["curve_10y_3m"] - curve_minimum
            >= parameters.curve_resteepen_pp
        )
    )

    # The one-month shift approximates the publication delay of unemployment data.
    signals["unemployment_available"] = signals["UNRATE"].shift(1)
    unemployment_3m = signals["unemployment_available"].rolling(3, min_periods=3).mean()
    prior_12m_minimum = unemployment_3m.shift(1).rolling(12, min_periods=12).min()
    signals["labor_deterioration"] = unemployment_3m - prior_12m_minimum
    signals["labor_risk"] = (
        signals["labor_deterioration"] >= parameters.labor_threshold_pp
    )

    # CAPE is also delayed one month because the public table is not point-in-time stamped.
    signals["cape_available"] = signals["CAPE"].shift(1)
    signals["cape_threshold"] = expanding_prior_quantile(
        signals["cape_available"],
        parameters.cape_quantile,
        parameters.expanding_min_months,
    )
    signals["valuation_risk"] = signals["cape_available"] > signals["cape_threshold"]

    ready_columns = [
        "trend_average",
        "volatility_threshold",
        "credit_threshold",
        "curve_10y_3m",
        "labor_deterioration",
        "cape_threshold",
    ]
    signals["signal_ready"] = signals[ready_columns].notna().all(axis=1)
    signals["risk_score"], signals["signal_equity_weight"] = _weights_from_factor_flags(
        signals
    )
    signals.loc[~signals["signal_ready"], ["risk_score", "signal_equity_weight"]] = np.nan
    return signals


def apply_strategy(
    signals: pd.DataFrame,
    signal_weight: pd.Series,
    transaction_cost_bps: float,
) -> pd.DataFrame:
    strategy = pd.DataFrame(index=signals.index)
    strategy["equity_weight"] = signal_weight.shift(1)
    strategy["turnover"] = strategy["equity_weight"].diff().abs().fillna(0.0)
    strategy["transaction_cost"] = strategy["turnover"] * transaction_cost_bps / 10_000.0
    strategy["return"] = (
        strategy["equity_weight"] * signals["market_return"]
        + (1.0 - strategy["equity_weight"]) * signals["rf_return"]
        - strategy["transaction_cost"]
    )
    strategy = strategy.dropna(subset=["return", "equity_weight"])
    strategy["wealth"] = (1.0 + strategy["return"]).cumprod()
    strategy["drawdown"] = strategy["wealth"] / strategy["wealth"].cummax() - 1.0
    return strategy


def trend_only_weight(signals: pd.DataFrame) -> pd.Series:
    weight = (signals["market_index"] >= signals["trend_average"]).astype(float)
    return weight.where(signals["signal_ready"])


def volatility_managed_weight(signals: pd.DataFrame, target_volatility: float = 0.12) -> pd.Series:
    weight = (target_volatility / signals["realized_volatility"]).clip(lower=0.25, upper=1.0)
    return weight.where(signals["signal_ready"])


def drawdown_series(returns: pd.Series) -> pd.Series:
    wealth = (1.0 + returns).cumprod()
    return wealth / wealth.cummax() - 1.0


def performance_metrics(
    returns: pd.Series,
    rf_returns: pd.Series,
    equity_weight: pd.Series,
    turnover: pd.Series,
    market_returns: pd.Series,
) -> dict[str, float | str]:
    aligned = pd.concat(
        [returns, rf_returns, equity_weight, turnover, market_returns],
        axis=1,
        sort=False,
    ).dropna()
    aligned.columns = ["return", "rf", "weight", "turnover", "market"]
    count = len(aligned)
    total_return = float((1.0 + aligned["return"]).prod() - 1.0)
    cagr = float((1.0 + total_return) ** (12.0 / count) - 1.0)
    annual_volatility = float(aligned["return"].std(ddof=1) * math.sqrt(12))
    excess = aligned["return"] - aligned["rf"]
    sharpe = float(excess.mean() / excess.std(ddof=1) * math.sqrt(12))
    drawdown = drawdown_series(aligned["return"])
    maximum_drawdown = float(drawdown.min())
    rolling_12m = (1.0 + aligned["return"]).rolling(12).apply(np.prod, raw=True) - 1.0
    negative_market = aligned["market"] < 0
    positive_market = aligned["market"] > 0

    return {
        "start": aligned.index.min().date().isoformat(),
        "end": aligned.index.max().date().isoformat(),
        "months": int(count),
        "cagr": cagr,
        "annual_volatility": annual_volatility,
        "sharpe_vs_cash": sharpe,
        "maximum_drawdown": maximum_drawdown,
        "calmar": cagr / abs(maximum_drawdown) if maximum_drawdown else np.nan,
        "worst_month": float(aligned["return"].min()),
        "worst_12m": float(rolling_12m.min()),
        "average_equity_weight": float(aligned["weight"].mean()),
        "annual_turnover": float(aligned["turnover"].mean() * 12),
        "defensive_month_share": float((aligned["weight"] < 0.999).mean()),
        "down_month_capture": float(
            aligned.loc[negative_market, "return"].mean()
            / aligned.loc[negative_market, "market"].mean()
        ),
        "up_month_capture": float(
            aligned.loc[positive_market, "return"].mean()
            / aligned.loc[positive_market, "market"].mean()
        ),
    }


def build_strategies(
    signals: pd.DataFrame, parameters: SignalParameters
) -> dict[str, pd.DataFrame]:
    strategies: dict[str, pd.DataFrame] = {}
    strategies["Buy & Hold"] = apply_strategy(
        signals,
        pd.Series(1.0, index=signals.index).where(signals["signal_ready"]),
        parameters.transaction_cost_bps,
    )
    strategies["Trend only"] = apply_strategy(
        signals, trend_only_weight(signals), parameters.transaction_cost_bps
    )
    strategies["Volatility managed"] = apply_strategy(
        signals, volatility_managed_weight(signals), parameters.transaction_cost_bps
    )
    strategies["Multi-factor"] = apply_strategy(
        signals, signals["signal_equity_weight"], parameters.transaction_cost_bps
    )
    return strategies


def metrics_table(
    strategies: dict[str, pd.DataFrame], signals: pd.DataFrame
) -> pd.DataFrame:
    rows = []
    for name, strategy in strategies.items():
        metrics = performance_metrics(
            strategy["return"],
            signals["rf_return"],
            strategy["equity_weight"],
            strategy["turnover"],
            signals["market_return"],
        )
        rows.append({"strategy": name, **metrics})
    return pd.DataFrame(rows).set_index("strategy")


def identify_market_crashes(
    market_wealth: pd.Series, threshold: float = -0.20
) -> pd.DataFrame:
    market_wealth = market_wealth.dropna()
    peak_date = market_wealth.index[0]
    peak_value = float(market_wealth.iloc[0])
    trough_date = peak_date
    trough_value = peak_value
    in_drawdown = False
    events: list[dict] = []

    for date, value_raw in market_wealth.iloc[1:].items():
        value = float(value_raw)
        if value >= peak_value:
            if in_drawdown:
                decline = trough_value / peak_value - 1.0
                if decline <= threshold:
                    events.append(
                        {
                            "peak": peak_date,
                            "trough": trough_date,
                            "recovery": date,
                            "market_drawdown": decline,
                        }
                    )
            peak_date, peak_value = date, value
            trough_date, trough_value = date, value
            in_drawdown = False
        else:
            if not in_drawdown:
                trough_date, trough_value = date, value
                in_drawdown = True
            elif value < trough_value:
                trough_date, trough_value = date, value

    if in_drawdown:
        decline = trough_value / peak_value - 1.0
        if decline <= threshold:
            events.append(
                {
                    "peak": peak_date,
                    "trough": trough_date,
                    "recovery": pd.NaT,
                    "market_drawdown": decline,
                }
            )
    return pd.DataFrame(events)


def enrich_crash_events(
    events: pd.DataFrame,
    strategies: dict[str, pd.DataFrame],
    multi_weight: pd.Series,
) -> pd.DataFrame:
    rows: list[dict] = []
    for _, event in events.iterrows():
        peak = pd.Timestamp(event["peak"])
        trough = pd.Timestamp(event["trough"])
        row = event.to_dict()
        for name, strategy in strategies.items():
            # The peak is measured at month-end, so the event return begins in
            # the following month and ends at the trough month.
            window = strategy.loc[
                (strategy.index > peak) & (strategy.index <= trough), "return"
            ]
            row[f"{name}_event_return"] = float((1.0 + window).prod() - 1.0)

        peak_weight = float(multi_weight.loc[peak])
        row["equity_weight_at_peak"] = peak_weight
        row["defensive_at_peak"] = peak_weight < 0.999
        row["severe_alert_at_peak"] = peak_weight <= 0.50

        pre_peak_3m = multi_weight.loc[peak - pd.DateOffset(months=3) : peak]
        row["severe_alert_within_3m_pre_peak"] = bool((pre_peak_3m <= 0.50).any())

        lookback_start = peak - pd.DateOffset(months=12)
        before_peak = multi_weight.loc[lookback_start:peak]
        severe_before = before_peak[before_peak <= 0.50]
        if len(severe_before):
            # The most recent pre-peak alert is the economically relevant one.
            alert_date = severe_before.index[-1]
            lead_months = (peak.year - alert_date.year) * 12 + peak.month - alert_date.month
        else:
            after_peak = multi_weight.loc[
                (multi_weight.index > peak) & (multi_weight.index <= trough)
            ]
            severe_after = after_peak[after_peak <= 0.50]
            if len(severe_after):
                alert_date = severe_after.index[0]
                delay = (alert_date.year - peak.year) * 12 + alert_date.month - peak.month
                lead_months = -delay
            else:
                alert_date = pd.NaT
                lead_months = np.nan
        row["first_severe_alert_date"] = alert_date
        row["severe_alert_lead_months_vs_peak"] = lead_months
        row["minimum_equity_weight_peak_to_trough"] = float(
            multi_weight.loc[peak:trough].min()
        )
        rows.append(row)
    enriched = pd.DataFrame(rows)
    if len(enriched):
        enriched["loss_avoided_vs_market"] = (
            enriched["Multi-factor_event_return"] - enriched["market_drawdown"]
        )
    return enriched


def forward_crash_labels(market_wealth: pd.Series, months: int = 12) -> pd.Series:
    values = market_wealth.to_numpy(dtype=float)
    labels = np.full(len(values), np.nan)
    for i in range(len(values) - months):
        forward_minimum = np.min(values[i + 1 : i + months + 1])
        labels[i] = float(forward_minimum / values[i] - 1.0 <= -0.20)
    return pd.Series(labels, index=market_wealth.index, name="forward_12m_crash")


def ordinal_auc(score: pd.Series, label: pd.Series) -> float:
    aligned = pd.concat([score, label], axis=1).dropna()
    positives = aligned.iloc[:, 1] == 1
    n_positive = int(positives.sum())
    n_negative = int((~positives).sum())
    if n_positive == 0 or n_negative == 0:
        return np.nan
    ranks = aligned.iloc[:, 0].rank(method="average")
    positive_rank_sum = float(ranks[positives].sum())
    return (
        positive_rank_sum - n_positive * (n_positive + 1) / 2
    ) / (n_positive * n_negative)


def classification_summary(signals: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    labels = forward_crash_labels(signals["market_index"])
    aligned = pd.concat(
        [signals["risk_score"], signals["signal_equity_weight"], labels], axis=1
    ).dropna()
    alert = aligned["signal_equity_weight"] <= 0.50
    actual = aligned["forward_12m_crash"] == 1
    true_positive = int((alert & actual).sum())
    false_positive = int((alert & ~actual).sum())
    false_negative = int((~alert & actual).sum())
    precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) else np.nan
    recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) else np.nan

    bins = pd.cut(
        aligned["risk_score"],
        bins=[-0.1, 1.0, 3.0, 5.0, 8.1],
        labels=["0–1", "2–3", "4–5", "6–8"],
    )
    calibration = (
        aligned.assign(score_band=bins)
        .groupby("score_band", observed=True)
        .agg(
            months=("forward_12m_crash", "size"),
            crash_months=("forward_12m_crash", "sum"),
            forward_12m_crash_rate=("forward_12m_crash", "mean"),
            average_equity_weight=("signal_equity_weight", "mean"),
        )
        .reset_index()
    )
    summary = {
        "definition": "At least a 20% decline from the current month within the next 12 months",
        "base_rate": float(actual.mean()),
        "alert_definition": "signal equity weight <= 50%",
        "auc_ordinal_risk_score": float(ordinal_auc(aligned["risk_score"], aligned["forward_12m_crash"])),
        "precision": float(precision),
        "recall": float(recall),
        "true_positive_months": true_positive,
        "false_positive_months": false_positive,
        "false_negative_months": false_negative,
    }
    return summary, calibration


def era_metrics(
    strategies: dict[str, pd.DataFrame], signals: pd.DataFrame
) -> pd.DataFrame:
    eras = {
        "1964–1989": ("1964-01-01", "1989-12-31"),
        "1990–2009": ("1990-01-01", "2009-12-31"),
        "2010–2026": ("2010-01-01", signals.index.max()),
    }
    rows: list[dict] = []
    for era, (start, end) in eras.items():
        for name, strategy in strategies.items():
            sliced = strategy.loc[start:end]
            if len(sliced) < 24:
                continue
            metrics = performance_metrics(
                sliced["return"],
                signals.loc[start:end, "rf_return"],
                sliced["equity_weight"],
                sliced["turnover"],
                signals.loc[start:end, "market_return"],
            )
            rows.append({"era": era, "strategy": name, **metrics})
    return pd.DataFrame(rows)


def ablation_analysis(
    signals: pd.DataFrame, parameters: SignalParameters
) -> pd.DataFrame:
    rows: list[dict] = []
    for excluded in [None, *FACTOR_WEIGHTS.keys()]:
        _, signal_weight = _weights_from_factor_flags(signals, excluded_factor=excluded)
        signal_weight = signal_weight.where(signals["signal_ready"])
        strategy = apply_strategy(signals, signal_weight, parameters.transaction_cost_bps)
        metrics = performance_metrics(
            strategy["return"],
            signals["rf_return"],
            strategy["equity_weight"],
            strategy["turnover"],
            signals["market_return"],
        )
        rows.append({"excluded_factor": excluded or "none", **metrics})
    return pd.DataFrame(rows)


def sensitivity_analysis(base: pd.DataFrame, parameters: SignalParameters) -> pd.DataFrame:
    rows: list[dict] = []
    grid = itertools.product(
        [0.70, 0.75, 0.80],
        [0.70, 0.75, 0.80],
        [0.75, 0.80, 0.85],
        [0.20, 0.30, 0.50],
    )
    for volatility_q, credit_q, cape_q, labor_threshold in grid:
        variant = SignalParameters(
            **{
                **asdict(parameters),
                "volatility_quantile": volatility_q,
                "credit_quantile": credit_q,
                "cape_quantile": cape_q,
                "labor_threshold_pp": labor_threshold,
            }
        )
        signals = construct_signals(base, variant)
        strategy = apply_strategy(
            signals, signals["signal_equity_weight"], variant.transaction_cost_bps
        )
        metrics = performance_metrics(
            strategy["return"],
            signals["rf_return"],
            strategy["equity_weight"],
            strategy["turnover"],
            signals["market_return"],
        )
        rows.append(
            {
                "volatility_quantile": volatility_q,
                "credit_quantile": credit_q,
                "cape_quantile": cape_q,
                "labor_threshold_pp": labor_threshold,
                **metrics,
            }
        )
    return pd.DataFrame(rows)


def transaction_cost_sensitivity(
    signals: pd.DataFrame, parameters: SignalParameters
) -> pd.DataFrame:
    rows = []
    for cost_bps in [0.0, 10.0, 25.0, 50.0]:
        strategy = apply_strategy(signals, signals["signal_equity_weight"], cost_bps)
        metrics = performance_metrics(
            strategy["return"],
            signals["rf_return"],
            strategy["equity_weight"],
            strategy["turnover"],
            signals["market_return"],
        )
        rows.append({"transaction_cost_bps": cost_bps, **metrics})
    return pd.DataFrame(rows)


def block_bootstrap(
    market_returns: pd.Series,
    strategy_returns: pd.Series,
    repetitions: int = 2_000,
    block_months: int = 12,
    seed: int = 20260804,
) -> pd.DataFrame:
    aligned = pd.concat([market_returns, strategy_returns], axis=1).dropna()
    aligned.columns = ["market", "strategy"]
    values = aligned.to_numpy(dtype=float)
    n_months = len(values)
    rng = np.random.default_rng(seed)
    rows = []
    for repetition in range(repetitions):
        sampled: list[np.ndarray] = []
        while sum(len(block) for block in sampled) < n_months:
            start = int(rng.integers(0, n_months - block_months + 1))
            sampled.append(values[start : start + block_months])
        draw = np.concatenate(sampled, axis=0)[:n_months]
        market, strategy = draw[:, 0], draw[:, 1]

        market_cagr = np.prod(1.0 + market) ** (12.0 / n_months) - 1.0
        strategy_cagr = np.prod(1.0 + strategy) ** (12.0 / n_months) - 1.0

        market_wealth = np.cumprod(1.0 + market)
        strategy_wealth = np.cumprod(1.0 + strategy)
        market_mdd = np.min(market_wealth / np.maximum.accumulate(market_wealth) - 1.0)
        strategy_mdd = np.min(
            strategy_wealth / np.maximum.accumulate(strategy_wealth) - 1.0
        )
        rows.append(
            {
                "repetition": repetition,
                "cagr_difference": strategy_cagr - market_cagr,
                "maximum_drawdown_improvement": strategy_mdd - market_mdd,
            }
        )
    return pd.DataFrame(rows)


def bootstrap_summary(bootstrap: pd.DataFrame) -> dict:
    return {
        "block_months": 12,
        "repetitions": int(len(bootstrap)),
        "cagr_difference_median": float(bootstrap["cagr_difference"].median()),
        "cagr_difference_5pct": float(bootstrap["cagr_difference"].quantile(0.05)),
        "cagr_difference_95pct": float(bootstrap["cagr_difference"].quantile(0.95)),
        "probability_cagr_difference_positive": float(
            (bootstrap["cagr_difference"] > 0).mean()
        ),
        "drawdown_improvement_median": float(
            bootstrap["maximum_drawdown_improvement"].median()
        ),
        "drawdown_improvement_5pct": float(
            bootstrap["maximum_drawdown_improvement"].quantile(0.05)
        ),
        "drawdown_improvement_95pct": float(
            bootstrap["maximum_drawdown_improvement"].quantile(0.95)
        ),
        "probability_drawdown_improvement_positive": float(
            (bootstrap["maximum_drawdown_improvement"] > 0).mean()
        ),
        "caveat": "Twelve-month block resampling preserves local dependence but not historical event order.",
    }


def _rolling_maximum_drawdown(values: np.ndarray) -> float:
    wealth = np.cumprod(1.0 + values)
    return float(np.min(wealth / np.maximum.accumulate(wealth) - 1.0))


def trend_lookback_stability(
    base: pd.DataFrame,
    parameters: SignalParameters,
    crash_events: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare 8–12 month trend rules on one common, lagged sample."""
    variants: dict[int, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for lookback in TREND_LOOKBACKS:
        variant_parameters = SignalParameters(
            **{**asdict(parameters), "trend_months": lookback}
        )
        variant_signals = construct_signals(base, variant_parameters)
        variant_strategy = apply_strategy(
            variant_signals,
            trend_only_weight(variant_signals),
            variant_parameters.transaction_cost_bps,
        )
        variants[lookback] = (variant_signals, variant_strategy)

    common_start = max(strategy.index.min() for _, strategy in variants.values())
    common_end = min(strategy.index.max() for _, strategy in variants.values())

    metric_rows: list[dict] = []
    era_rows: list[dict] = []
    event_rows = crash_events[["peak", "trough", "market_drawdown"]].copy()
    rolling_rows: list[pd.DataFrame] = []

    for lookback, (variant_signals, strategy) in variants.items():
        strategy = strategy.loc[common_start:common_end].copy()
        metrics = performance_metrics(
            strategy["return"],
            variant_signals.loc[common_start:common_end, "rf_return"],
            strategy["equity_weight"],
            strategy["turnover"],
            variant_signals.loc[common_start:common_end, "market_return"],
        )
        metric_rows.append({"lookback_months": lookback, **metrics})

        for era, (start, end) in TREND_ERAS.items():
            sliced = strategy.loc[start:end]
            era_result = performance_metrics(
                sliced["return"],
                variant_signals.loc[start:end, "rf_return"],
                sliced["equity_weight"],
                sliced["turnover"],
                variant_signals.loc[start:end, "market_return"],
            )
            era_rows.append(
                {"era": era, "lookback_months": lookback, **era_result}
            )

        event_returns: list[float] = []
        for _, event in crash_events.iterrows():
            peak = pd.Timestamp(event["peak"])
            trough = pd.Timestamp(event["trough"])
            window = strategy.loc[
                (strategy.index > peak) & (strategy.index <= trough), "return"
            ]
            event_returns.append(float((1.0 + window).prod() - 1.0))
        event_rows[f"trend_{lookback}m_event_return"] = event_returns

        rolling_cagr = (
            (1.0 + strategy["return"])
            .rolling(120, min_periods=120)
            .apply(np.prod, raw=True)
            ** (12.0 / 120.0)
            - 1.0
        )
        rolling_drawdown = strategy["return"].rolling(
            120, min_periods=120
        ).apply(_rolling_maximum_drawdown, raw=True)
        rolling_rows.append(
            pd.DataFrame(
                {
                    "date": strategy.index,
                    "lookback_months": lookback,
                    "rolling_10y_cagr": rolling_cagr.to_numpy(),
                    "rolling_10y_maximum_drawdown": rolling_drawdown.to_numpy(),
                }
            ).dropna()
        )

    metrics_frame = pd.DataFrame(metric_rows).sort_values("lookback_months")
    metrics_frame["cagr_rank"] = metrics_frame["cagr"].rank(
        ascending=False, method="min"
    ).astype(int)
    metrics_frame["calmar_rank"] = metrics_frame["calmar"].rank(
        ascending=False, method="min"
    ).astype(int)

    eras_frame = pd.DataFrame(era_rows)
    eras_frame["cagr_rank_within_era"] = eras_frame.groupby("era")["cagr"].rank(
        ascending=False, method="min"
    ).astype(int)

    for lookback in TREND_LOOKBACKS:
        event_rows[f"trend_{lookback}m_loss_avoided"] = (
            event_rows[f"trend_{lookback}m_event_return"]
            - event_rows["market_drawdown"]
        )

    rolling_frame = pd.concat(rolling_rows, ignore_index=True)

    benchmark_returns = variants[10][1].loc[common_start:common_end, "return"]
    bootstrap_rows: list[dict] = []
    for lookback in TREND_LOOKBACKS:
        if lookback == 10:
            continue
        variant_returns = variants[lookback][1].loc[common_start:common_end, "return"]
        comparison = block_bootstrap(
            benchmark_returns,
            variant_returns,
            repetitions=2_000,
            block_months=12,
            seed=20260804,
        )
        bootstrap_rows.append(
            {
                "lookback_months": lookback,
                "repetitions": len(comparison),
                "cagr_difference_vs_10m_median": comparison[
                    "cagr_difference"
                ].median(),
                "cagr_difference_vs_10m_5pct": comparison[
                    "cagr_difference"
                ].quantile(0.05),
                "cagr_difference_vs_10m_95pct": comparison[
                    "cagr_difference"
                ].quantile(0.95),
                "probability_cagr_higher_than_10m": (
                    comparison["cagr_difference"] > 0
                ).mean(),
                "maximum_drawdown_difference_vs_10m_median": comparison[
                    "maximum_drawdown_improvement"
                ].median(),
                "maximum_drawdown_difference_vs_10m_5pct": comparison[
                    "maximum_drawdown_improvement"
                ].quantile(0.05),
                "maximum_drawdown_difference_vs_10m_95pct": comparison[
                    "maximum_drawdown_improvement"
                ].quantile(0.95),
                "probability_maximum_drawdown_smaller_than_10m": (
                    comparison["maximum_drawdown_improvement"] > 0
                ).mean(),
            }
        )
    bootstrap_frame = pd.DataFrame(bootstrap_rows)
    return metrics_frame, eras_frame, event_rows, rolling_frame, bootstrap_frame


def trend_stability_summary(
    metrics: pd.DataFrame,
    eras: pd.DataFrame,
    events: pd.DataFrame,
    bootstrap: pd.DataFrame,
) -> dict:
    benchmark = metrics.loc[metrics["lookback_months"] == 10].iloc[0]
    era_winners = (
        eras.loc[eras.groupby("era")["cagr"].idxmax(), ["era", "lookback_months"]]
        .set_index("era")["lookback_months"]
        .astype(int)
        .to_dict()
    )
    event_loss_columns = [
        f"trend_{lookback}m_loss_avoided" for lookback in TREND_LOOKBACKS
    ]
    event_medians = {
        str(lookback): float(events[f"trend_{lookback}m_loss_avoided"].median())
        for lookback in TREND_LOOKBACKS
    }
    return {
        "lookbacks_tested": list(TREND_LOOKBACKS),
        "common_start": str(metrics["start"].iloc[0]),
        "common_end": str(metrics["end"].iloc[0]),
        "best_full_sample_cagr_lookback": int(
            metrics.loc[metrics["cagr"].idxmax(), "lookback_months"]
        ),
        "best_full_sample_calmar_lookback": int(
            metrics.loc[metrics["calmar"].idxmax(), "lookback_months"]
        ),
        "ten_month_cagr_rank": int(benchmark["cagr_rank"]),
        "ten_month_calmar_rank": int(benchmark["calmar_rank"]),
        "cagr_range_across_8_to_12": float(metrics["cagr"].max() - metrics["cagr"].min()),
        "maximum_drawdown_range_across_8_to_12": float(
            metrics["maximum_drawdown"].max() - metrics["maximum_drawdown"].min()
        ),
        "turnover_range_across_8_to_12": float(
            metrics["annual_turnover"].max() - metrics["annual_turnover"].min()
        ),
        "era_cagr_winners": era_winners,
        "median_crash_loss_avoided_by_lookback": event_medians,
        "event_loss_avoided_range": float(
            events[event_loss_columns].median().max()
            - events[event_loss_columns].median().min()
        ),
        "bootstrap_vs_10m": bootstrap.to_dict(orient="records"),
    }


def data_quality_checks(
    base: pd.DataFrame,
    signals: pd.DataFrame,
    strategies: dict[str, pd.DataFrame],
    events: pd.DataFrame,
) -> pd.DataFrame:
    checks: list[dict] = []

    checks.append(
        {
            "check": "monthly_index_unique",
            "status": "pass" if base.index.is_unique else "fail",
            "evidence": f"duplicate months={int(base.index.duplicated().sum())}",
            "severity_if_failed": "critical",
        }
    )
    checks.append(
        {
            "check": "market_return_identity",
            "status": "pass"
            if np.allclose(
                base["market_return"], base["Mkt-RF"] + base["RF"], equal_nan=True
            )
            else "fail",
            "evidence": "market_return == Mkt-RF + RF",
            "severity_if_failed": "critical",
        }
    )

    evaluation = signals.loc[signals["signal_ready"]].copy()
    required = [
        "market_return",
        "rf_return",
        "BAA10YM",
        "curve_10y_3m",
        "unemployment_available",
        "cape_available",
        "risk_score",
        "signal_equity_weight",
    ]
    missing = int(evaluation[required].isna().sum().sum())
    checks.append(
        {
            "check": "evaluation_inputs_complete",
            "status": "pass" if missing == 0 else "fail",
            "evidence": f"missing cells after readiness gate={missing}",
            "severity_if_failed": "critical",
        }
    )

    max_abs_return = float(evaluation["market_return"].abs().max())
    checks.append(
        {
            "check": "monthly_return_range",
            "status": "pass" if max_abs_return < 0.40 else "review",
            "evidence": f"max absolute monthly market return={max_abs_return:.1%}",
            "severity_if_failed": "high",
        }
    )

    prefix_dates = evaluation.index[:: max(1, len(evaluation) // 8)][-8:]
    prefix_differences = []
    parameters = SignalParameters()
    for cut_date in prefix_dates:
        prefix = construct_signals(base.loc[:cut_date], parameters)
        full_score = signals.loc[cut_date, "risk_score"]
        prefix_score = prefix.loc[cut_date, "risk_score"]
        prefix_differences.append(abs(float(full_score) - float(prefix_score)))
    maximum_prefix_difference = max(prefix_differences, default=np.nan)
    checks.append(
        {
            "check": "prefix_invariance_no_future_thresholds",
            "status": "pass" if maximum_prefix_difference == 0 else "fail",
            "evidence": f"max score difference across prefix reruns={maximum_prefix_difference}",
            "severity_if_failed": "critical",
        }
    )

    implemented_weight = strategies["Multi-factor"]["equity_weight"]
    expected_weight = signals["signal_equity_weight"].shift(1).reindex(
        implemented_weight.index
    )
    lag_difference = float((implemented_weight - expected_weight).abs().max())
    checks.append(
        {
            "check": "one_month_execution_lag",
            "status": "pass" if lag_difference == 0 else "fail",
            "evidence": "month-t signal is applied to month-(t+1) return",
            "severity_if_failed": "critical",
        }
    )

    event_identity_difference = (
        float(
            (
                events["Buy & Hold_event_return"] - events["market_drawdown"]
            ).abs().max()
        )
        if len(events)
        else 0.0
    )
    checks.append(
        {
            "check": "crash_event_market_return_identity",
            "status": "pass" if event_identity_difference < 1e-10 else "fail",
            "evidence": (
                "max |buy-and-hold event return - market drawdown|="
                f"{event_identity_difference:.3g}"
            ),
            "severity_if_failed": "critical",
        }
    )

    checks.extend(
        [
            {
                "check": "single_month_unemployment_imputation",
                "status": "caveat",
                "evidence": (
                    "single-month UNRATE observations carried forward="
                    f"{int(evaluation['UNRATE_imputed'].sum())}"
                ),
                "severity_if_failed": "medium",
            },
            {
                "check": "unemployment_vintage_risk",
                "status": "caveat",
                "evidence": "UNRATE is lagged for release timing, but FRED history includes revisions.",
                "severity_if_failed": "medium",
            },
            {
                "check": "credit_proxy_risk",
                "status": "caveat",
                "evidence": "BAA10YM is a long-history credit proxy, not the Fed excess bond premium.",
                "severity_if_failed": "medium",
            },
            {
                "check": "recession_label_separation",
                "status": "pass",
                "evidence": "USREC is used only in charts and event context, never in score construction.",
                "severity_if_failed": "critical",
            },
        ]
    )
    return pd.DataFrame(checks)


def trend_stability_quality_checks(
    trend_metrics: pd.DataFrame,
    trend_bootstrap: pd.DataFrame,
    baseline_metrics: pd.DataFrame,
) -> pd.DataFrame:
    ten_month = trend_metrics.loc[trend_metrics["lookback_months"] == 10].iloc[0]
    baseline = baseline_metrics.loc["Trend only"]
    identity_difference = max(
        abs(float(ten_month["cagr"]) - float(baseline["cagr"])),
        abs(
            float(ten_month["maximum_drawdown"])
            - float(baseline["maximum_drawdown"])
        ),
    )
    common_months = trend_metrics["months"].nunique() == 1
    expected_lookbacks = set(trend_metrics["lookback_months"]) == set(TREND_LOOKBACKS)
    bootstrap_complete = (
        set(trend_bootstrap["lookback_months"]) == {8, 9, 11, 12}
        and (trend_bootstrap["repetitions"] == 2_000).all()
    )
    return pd.DataFrame(
        [
            {
                "check": "trend_lookback_common_sample",
                "status": "pass" if common_months else "fail",
                "evidence": (
                    "unique month counts across 8–12m variants="
                    f"{trend_metrics['months'].nunique()}"
                ),
                "severity_if_failed": "critical",
            },
            {
                "check": "trend_lookback_set_complete",
                "status": "pass" if expected_lookbacks else "fail",
                "evidence": f"lookbacks={sorted(trend_metrics['lookback_months'].tolist())}",
                "severity_if_failed": "critical",
            },
            {
                "check": "ten_month_baseline_identity",
                "status": "pass" if identity_difference < 1e-12 else "fail",
                "evidence": f"max CAGR/MDD difference={identity_difference:.3g}",
                "severity_if_failed": "critical",
            },
            {
                "check": "trend_bootstrap_repetitions_complete",
                "status": "pass" if bootstrap_complete else "fail",
                "evidence": "2,000 twelve-month block draws for 8m, 9m, 11m, and 12m vs 10m",
                "severity_if_failed": "high",
            },
        ]
    )


def _format_axes(axis: plt.Axes) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color=PALETTE["light_grey"], linewidth=0.7, alpha=0.65)
    axis.tick_params(colors=PALETTE["ink"], labelsize=9)


def plot_performance(
    strategies: dict[str, pd.DataFrame], output_path: Path
) -> None:
    colors = {
        "Buy & Hold": PALETTE["grey"],
        "Trend only": PALETTE["orange"],
        "Volatility managed": PALETTE["gold"],
        "Multi-factor": PALETTE["blue"],
    }
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, height_ratios=[1.4, 1])
    for name, strategy in strategies.items():
        normalized = strategy["wealth"] / strategy["wealth"].iloc[0]
        axes[0].plot(normalized.index, normalized, label=name, color=colors[name], linewidth=2.0)
        axes[1].plot(
            strategy.index,
            strategy["drawdown"],
            label=name,
            color=colors[name],
            linewidth=1.5,
        )
    axes[0].set_yscale("log")
    axes[0].set_title("Cumulative wealth by strategy", loc="left", color=PALETTE["ink"], weight="bold")
    axes[0].set_ylabel("Growth of $1, log scale")
    axes[0].legend(frameon=False, ncol=4, loc="upper left")
    axes[1].set_title("Drawdown by strategy", loc="left", color=PALETTE["ink"], weight="bold")
    axes[1].set_ylabel("Drawdown")
    axes[1].yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    for axis in axes:
        _format_axes(axis)
    fig.suptitle(
        "U.S. equity market, monthly total returns; next-month execution; 10 bps turnover cost",
        x=0.125,
        y=0.99,
        ha="left",
        fontsize=10,
        color=PALETTE["grey"],
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_signal_history(signals: pd.DataFrame, output_path: Path) -> None:
    ready = signals.loc[signals["signal_ready"]].copy()
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.8), sharex=True)
    axes[0].step(ready.index, ready["risk_score"], where="post", color=PALETTE["blue"], linewidth=1.7)
    axes[0].set_ylim(-0.2, 8.4)
    axes[0].set_yticks(range(0, 9, 2))
    axes[0].set_title("Composite risk score", loc="left", color=PALETTE["ink"], weight="bold")
    axes[0].set_ylabel("Points (0–8)")

    axes[1].step(
        ready.index,
        ready["signal_equity_weight"],
        where="post",
        color=PALETTE["olive"],
        linewidth=1.7,
    )
    axes[1].set_ylim(0.15, 1.05)
    axes[1].set_yticks([0.25, 0.50, 0.75, 1.0])
    axes[1].yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    axes[1].set_title("Signal equity weight before one-month execution lag", loc="left", color=PALETTE["ink"], weight="bold")
    axes[1].set_ylabel("Equity weight")

    recession = ready["USREC"].fillna(0) > 0
    starts = ready.index[recession & ~recession.shift(1, fill_value=False)]
    ends = ready.index[~recession & recession.shift(1, fill_value=False)]
    for start in starts:
        matching_end = ends[ends > start]
        end = matching_end[0] if len(matching_end) else ready.index.max()
        for axis in axes:
            axis.axvspan(start, end, color=PALETTE["light_grey"], alpha=0.45, linewidth=0)
    for axis in axes:
        _format_axes(axis)
    fig.suptitle(
        "Grey bands are retrospective NBER recessions and do not enter the signal",
        x=0.125,
        y=0.99,
        ha="left",
        fontsize=10,
        color=PALETTE["grey"],
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_crash_events(events: pd.DataFrame, output_path: Path) -> None:
    labels = [pd.Timestamp(date).strftime("%Y-%m") for date in events["peak"]]
    positions = np.arange(len(events))
    width = 0.36
    fig, axis = plt.subplots(figsize=(12, 5.6))
    axis.bar(
        positions - width / 2,
        events["market_drawdown"],
        width,
        label="Buy & Hold market",
        color=PALETTE["grey"],
        edgecolor=PALETTE["ink"],
        linewidth=0.5,
    )
    axis.bar(
        positions + width / 2,
        events["Multi-factor_event_return"],
        width,
        label="Multi-factor",
        color=PALETTE["blue"],
        edgecolor=PALETTE["ink"],
        linewidth=0.5,
    )
    axis.axhline(0, color=PALETTE["ink"], linewidth=0.8)
    axis.set_xticks(positions, labels, rotation=35, ha="right")
    axis.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    axis.set_ylabel("Return from market peak to market trough")
    axis.set_title("Returns during monthly market drawdowns of 20% or more", loc="left", color=PALETTE["ink"], weight="bold")
    axis.legend(frameon=False, ncol=2, loc="lower right")
    _format_axes(axis)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_sensitivity(
    sensitivity: pd.DataFrame, benchmark_metrics: pd.Series, output_path: Path
) -> None:
    fig, axis = plt.subplots(figsize=(9, 6.5))
    axis.scatter(
        sensitivity["maximum_drawdown"],
        sensitivity["cagr"],
        s=28,
        alpha=0.55,
        color=PALETTE["gold"],
        edgecolor=PALETTE["ink"],
        linewidth=0.35,
        label="81 pre-specified variants",
    )
    axis.scatter(
        [benchmark_metrics["maximum_drawdown"]],
        [benchmark_metrics["cagr"]],
        s=95,
        marker="D",
        color=PALETTE["grey"],
        edgecolor=PALETTE["ink"],
        linewidth=0.8,
        label="Buy & Hold",
        zorder=5,
    )
    axis.xaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    axis.yaxis.set_major_formatter(lambda value, _: f"{value:.1%}")
    axis.set_xlabel("Maximum drawdown")
    axis.set_ylabel("CAGR")
    axis.set_title("Parameter-grid outcomes", loc="left", color=PALETTE["ink"], weight="bold")
    axis.legend(frameon=False, loc="best")
    _format_axes(axis)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_calibration(calibration: pd.DataFrame, output_path: Path) -> None:
    fig, axis = plt.subplots(figsize=(8.5, 5.4))
    positions = np.arange(len(calibration))
    bars = axis.bar(
        positions,
        calibration["forward_12m_crash_rate"],
        color=PALETTE["orange"],
        edgecolor=PALETTE["ink"],
        linewidth=0.6,
    )
    axis.set_xticks(positions, calibration["score_band"].astype(str))
    axis.set_xlabel("Composite risk-score band")
    axis.set_ylabel("Forward 12-month crash-label rate")
    axis.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    axis.set_title("Forward crash-label rate by risk-score band", loc="left", color=PALETTE["ink"], weight="bold")
    for bar, rate, count in zip(
        bars,
        calibration["forward_12m_crash_rate"],
        calibration["months"],
    ):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{rate:.1%}\nn={int(count)}",
            ha="center",
            va="bottom",
            fontsize=9,
            color=PALETTE["ink"],
        )
    _format_axes(axis)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_trend_lookback_stability(
    metrics: pd.DataFrame, output_path: Path
) -> None:
    x = metrics["lookback_months"].to_numpy()
    panels = [
        ("cagr", "CAGR", lambda value: f"{value:.1%}"),
        (
            "maximum_drawdown",
            "Maximum drawdown (focused scale)",
            lambda value: f"{value:.1%}",
        ),
        ("sharpe_vs_cash", "Sharpe ratio vs cash", lambda value: f"{value:.2f}"),
        ("annual_turnover", "Annual turnover", lambda value: f"{value:.1%}"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5), sharex=True)
    for axis, (column, title, formatter) in zip(axes.flat, panels):
        y = metrics[column].to_numpy(dtype=float)
        axis.plot(
            x,
            y,
            color=PALETTE["blue"],
            marker="o",
            markerfacecolor="white",
            markeredgecolor=PALETTE["blue"],
            linewidth=1.8,
        )
        benchmark = metrics.loc[metrics["lookback_months"] == 10].iloc[0]
        axis.scatter(
            [10],
            [benchmark[column]],
            marker="D",
            s=70,
            color=PALETTE["orange"],
            edgecolor=PALETTE["ink"],
            linewidth=0.6,
            zorder=5,
        )
        axis.annotate(
            formatter(float(benchmark[column])),
            (10, float(benchmark[column])),
            xytext=(7, 7),
            textcoords="offset points",
            fontsize=8.5,
            color=PALETTE["ink"],
        )
        axis.set_title(title, loc="left", color=PALETTE["ink"], weight="bold")
        axis.set_xticks(TREND_LOOKBACKS)
        if column in {"cagr", "maximum_drawdown", "annual_turnover"}:
            axis.yaxis.set_major_formatter(lambda value, _: f"{value:.1%}")
        _format_axes(axis)
    for axis in axes[-1]:
        axis.set_xlabel("Moving-average lookback (months)")
    fig.suptitle(
        "Trend lookback parameter comparison",
        x=0.08,
        y=0.995,
        ha="left",
        fontsize=15,
        color=PALETTE["ink"],
        weight="bold",
    )
    fig.text(
        0.08,
        0.955,
        "1963-05 to 2026-06 · monthly total returns · next-month execution · 10 bps turnover cost · orange diamond = 10 months",
        ha="left",
        fontsize=9.5,
        color=PALETTE["grey"],
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_trend_rolling_ranges(rolling: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.2), sharex=True)
    panels = [
        ("rolling_10y_cagr", "Rolling 10-year CAGR"),
        ("rolling_10y_maximum_drawdown", "Rolling 10-year maximum drawdown"),
    ]
    for axis, (column, title) in zip(axes, panels):
        pivot = rolling.pivot(index="date", columns="lookback_months", values=column)
        lower = pivot.min(axis=1)
        upper = pivot.max(axis=1)
        axis.fill_between(
            pivot.index,
            lower,
            upper,
            color=PALETTE["light_grey"],
            alpha=0.75,
            label="8–12 month range",
        )
        axis.plot(
            pivot.index,
            pivot[10],
            color=PALETTE["blue"],
            linewidth=1.8,
            label="10-month rule",
        )
        axis.axhline(0, color=PALETTE["ink"], linewidth=0.7, alpha=0.7)
        axis.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
        axis.set_title(title, loc="left", color=PALETTE["ink"], weight="bold")
        axis.set_ylabel("Annualized return" if "cagr" in column else "Drawdown")
        _format_axes(axis)
    axes[0].legend(frameon=False, ncol=2, loc="upper left")
    fig.suptitle(
        "Rolling stability of 8–12 month trend rules",
        x=0.08,
        y=0.995,
        ha="left",
        fontsize=15,
        color=PALETTE["ink"],
        weight="bold",
    )
    fig.text(
        0.08,
        0.955,
        "Each point uses the trailing 120 monthly strategy returns; shaded band is the cross-parameter minimum-to-maximum range",
        ha="left",
        fontsize=9.5,
        color=PALETTE["grey"],
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_trend_era_heatmap(eras: pd.DataFrame, output_path: Path) -> None:
    cagr = eras.pivot(index="era", columns="lookback_months", values="cagr")
    cagr = cagr.reindex(index=list(TREND_ERAS), columns=list(TREND_LOOKBACKS))
    difference_pp = (cagr.sub(cagr[10], axis=0) * 100.0).to_numpy(dtype=float)
    magnitude = max(float(np.abs(difference_pp).max()), 0.1)
    cmap = LinearSegmentedColormap.from_list(
        "orange_neutral_blue",
        [PALETTE["orange"], "#f5f6f7", PALETTE["blue"]],
    )
    norm = TwoSlopeNorm(vmin=-magnitude, vcenter=0.0, vmax=magnitude)
    fig, axis = plt.subplots(figsize=(9.2, 4.5))
    image = axis.imshow(difference_pp, cmap=cmap, norm=norm, aspect="auto")
    axis.set_xticks(np.arange(len(TREND_LOOKBACKS)), TREND_LOOKBACKS)
    axis.set_yticks(np.arange(len(TREND_ERAS)), list(TREND_ERAS))
    axis.set_xlabel("Moving-average lookback (months)")
    for row in range(difference_pp.shape[0]):
        for column in range(difference_pp.shape[1]):
            value = difference_pp[row, column]
            axis.text(
                column,
                row,
                f"{value:+.2f} pp",
                ha="center",
                va="center",
                fontsize=9,
                color=PALETTE["ink"],
            )
    axis.set_title(
        "CAGR difference versus the 10-month rule by era",
        loc="left",
        color=PALETTE["ink"],
        weight="bold",
        pad=28,
    )
    axis.text(
        0,
        1.02,
        "Percentage points; positive values outperform 10 months within the same era",
        transform=axis.transAxes,
        ha="left",
        fontsize=9.5,
        color=PALETTE["grey"],
    )
    colorbar = fig.colorbar(image, ax=axis, shrink=0.82, pad=0.03)
    colorbar.set_label("CAGR difference (percentage points)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run_research() -> dict:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    parameters = SignalParameters()
    base, source_manifest = load_monthly_dataset()
    signals = construct_signals(base, parameters)
    strategies = build_strategies(signals, parameters)
    metrics = metrics_table(strategies, signals)

    common_start = max(strategy.index.min() for strategy in strategies.values())
    common_end = min(strategy.index.max() for strategy in strategies.values())
    market_wealth = (1.0 + signals.loc[common_start:common_end, "market_return"]).cumprod()
    raw_events = identify_market_crashes(market_wealth)
    events = enrich_crash_events(
        raw_events,
        strategies,
        strategies["Multi-factor"]["equity_weight"],
    )

    classification, calibration = classification_summary(signals.loc[common_start:common_end])
    eras = era_metrics(strategies, signals)
    ablation = ablation_analysis(signals, parameters)
    sensitivity = sensitivity_analysis(base, parameters)
    cost_sensitivity = transaction_cost_sensitivity(signals, parameters)
    bootstrap = block_bootstrap(
        strategies["Buy & Hold"]["return"],
        strategies["Multi-factor"]["return"],
    )
    bootstrap_stats = bootstrap_summary(bootstrap)
    (
        trend_metrics,
        trend_eras,
        trend_events,
        trend_rolling,
        trend_bootstrap,
    ) = trend_lookback_stability(base, parameters, raw_events)
    trend_summary = trend_stability_summary(
        trend_metrics, trend_eras, trend_events, trend_bootstrap
    )
    quality = data_quality_checks(base, signals, strategies, events)
    quality = pd.concat(
        [
            quality,
            trend_stability_quality_checks(trend_metrics, trend_bootstrap, metrics),
        ],
        ignore_index=True,
    )

    latest = signals.loc[signals["signal_ready"]].iloc[-1]
    latest_factors = {
        factor: bool(latest[factor]) for factor in FACTOR_WEIGHTS
    }
    latest_signal = {
        "as_of": latest.name.date().isoformat(),
        "risk_score": float(latest["risk_score"]),
        "next_month_equity_weight": float(latest["signal_equity_weight"]),
        "factors": latest_factors,
        "implementation_status": "research signal; not portfolio-specific or execution-ready",
    }

    sensitivity_summary = {
        "variants": int(len(sensitivity)),
        "cagr_10pct": float(sensitivity["cagr"].quantile(0.10)),
        "cagr_median": float(sensitivity["cagr"].median()),
        "cagr_90pct": float(sensitivity["cagr"].quantile(0.90)),
        "maximum_drawdown_10pct": float(sensitivity["maximum_drawdown"].quantile(0.10)),
        "maximum_drawdown_median": float(sensitivity["maximum_drawdown"].median()),
        "maximum_drawdown_90pct": float(sensitivity["maximum_drawdown"].quantile(0.90)),
        "share_with_smaller_drawdown_than_buy_hold": float(
            (
                sensitivity["maximum_drawdown"]
                > metrics.loc["Buy & Hold", "maximum_drawdown"]
            ).mean()
        ),
        "share_with_higher_cagr_than_buy_hold": float(
            (sensitivity["cagr"] > metrics.loc["Buy & Hold", "cagr"]).mean()
        ),
    }

    summary = {
        "study_title": "Literature-informed U.S. equity crash-signal backtest",
        "study_status": "share with caveats",
        "parameters": asdict(parameters),
        "factor_weights": FACTOR_WEIGHTS,
        "backtest_start": common_start.date().isoformat(),
        "backtest_end": common_end.date().isoformat(),
        "metrics": metrics.reset_index().to_dict(orient="records"),
        "classification": classification,
        "crash_event_count": int(len(events)),
        "crash_events_defensive_at_peak": int(
            events["defensive_at_peak"].sum() if len(events) else 0
        ),
        "crash_events_severe_alert_at_peak": int(
            events["severe_alert_at_peak"].sum() if len(events) else 0
        ),
        "crash_events_severe_alert_within_3m_pre_peak": int(
            events["severe_alert_within_3m_pre_peak"].sum() if len(events) else 0
        ),
        "crash_events_severe_alert_by_trough": int(
            (events["minimum_equity_weight_peak_to_trough"] <= 0.50).sum()
            if len(events)
            else 0
        ),
        "median_loss_avoided_during_crashes": float(
            events["loss_avoided_vs_market"].median() if len(events) else np.nan
        ),
        "sensitivity": sensitivity_summary,
        "bootstrap": bootstrap_stats,
        "trend_lookback_stability": trend_summary,
        "latest_signal": latest_signal,
        "source_manifest_retrieved_at": source_manifest["retrieved_at_utc"],
        "known_limitations": [
            "Rules are literature-informed hypotheses rather than coefficients estimated on an independent training sample.",
            "UNRATE is release-lagged but not a full ALFRED real-time vintage panel.",
            "A missing single-month UNRATE observation is carried forward once and audit-flagged.",
            "BAA10YM is a long-history proxy for the excess bond premium used in Fed research.",
            "Monthly data cannot capture intramonth crash gaps or exact trade slippage.",
            "The Fama-French market portfolio is a broad U.S. equity total-return proxy, not the S&P 500 index itself.",
            "No tax, bid-ask spread, management fee, or portfolio-specific constraint is modeled beyond turnover costs.",
        ],
    }

    metrics.to_csv(RESULT_DIR / "strategy_metrics.csv")
    events.to_csv(RESULT_DIR / "crash_events.csv", index=False)
    calibration.to_csv(RESULT_DIR / "score_calibration.csv", index=False)
    eras.to_csv(RESULT_DIR / "era_metrics.csv", index=False)
    ablation.to_csv(RESULT_DIR / "factor_ablation.csv", index=False)
    sensitivity.to_csv(RESULT_DIR / "parameter_sensitivity.csv", index=False)
    cost_sensitivity.to_csv(RESULT_DIR / "transaction_cost_sensitivity.csv", index=False)
    bootstrap.to_csv(RESULT_DIR / "block_bootstrap.csv", index=False)
    trend_metrics.to_csv(RESULT_DIR / "trend_lookback_metrics.csv", index=False)
    trend_eras.to_csv(RESULT_DIR / "trend_lookback_era_metrics.csv", index=False)
    trend_events.to_csv(RESULT_DIR / "trend_lookback_crash_events.csv", index=False)
    trend_rolling.to_csv(RESULT_DIR / "trend_lookback_rolling_10y.csv", index=False)
    trend_bootstrap.to_csv(
        RESULT_DIR / "trend_lookback_bootstrap_vs_10m.csv", index=False
    )
    quality.to_csv(RESULT_DIR / "data_quality_checks.csv", index=False)

    monthly = signals.loc[common_start:common_end, [
        "market_return",
        "rf_return",
        "market_index",
        "BAA10YM",
        "curve_10y_3m",
        "unemployment_available",
        "labor_deterioration",
        "CAPE",
        "realized_volatility",
        *FACTOR_WEIGHTS.keys(),
        "risk_score",
        "signal_equity_weight",
        "USREC",
    ]].copy()
    for name, strategy in strategies.items():
        safe_name = name.lower().replace(" & ", "_").replace(" ", "_").replace("-", "_")
        monthly[f"{safe_name}_weight"] = strategy["equity_weight"]
        monthly[f"{safe_name}_return"] = strategy["return"]
        monthly[f"{safe_name}_wealth"] = strategy["wealth"]
    monthly.to_csv(RESULT_DIR / "monthly_backtest.csv", index_label="date")

    (RESULT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    (RESULT_DIR / "research_manifest.json").write_text(
        json.dumps(
            {
                "summary": "summary.json",
                "primary_tables": [
                    "strategy_metrics.csv",
                    "crash_events.csv",
                    "score_calibration.csv",
                    "era_metrics.csv",
                    "factor_ablation.csv",
                    "parameter_sensitivity.csv",
                    "transaction_cost_sensitivity.csv",
                    "trend_lookback_metrics.csv",
                    "trend_lookback_era_metrics.csv",
                    "trend_lookback_crash_events.csv",
                    "trend_lookback_bootstrap_vs_10m.csv",
                    "data_quality_checks.csv",
                ],
                "audit_tables": [
                    "monthly_backtest.csv",
                    "block_bootstrap.csv",
                    "trend_lookback_rolling_10y.csv",
                ],
                "figures": [
                    "figures/performance_and_drawdown.png",
                    "figures/signal_history.png",
                    "figures/crash_event_comparison.png",
                    "figures/parameter_grid.png",
                    "figures/score_calibration.png",
                    "figures/trend_lookback_stability.png",
                    "figures/trend_lookback_rolling_ranges.png",
                    "figures/trend_lookback_era_heatmap.png",
                ],
                "code": [
                    "backtest/fetch_crash_signal_data.py",
                    "backtest/crash_signal_research.py",
                    "backtest/build_crash_signal_notebook.py",
                ],
                "source_manifest": "data/crash_signal/source_manifest.json",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    plot_performance(strategies, FIGURE_DIR / "performance_and_drawdown.png")
    plot_signal_history(signals, FIGURE_DIR / "signal_history.png")
    plot_crash_events(events, FIGURE_DIR / "crash_event_comparison.png")
    plot_sensitivity(
        sensitivity,
        metrics.loc["Buy & Hold"],
        FIGURE_DIR / "parameter_grid.png",
    )
    plot_calibration(calibration, FIGURE_DIR / "score_calibration.png")
    plot_trend_lookback_stability(
        trend_metrics, FIGURE_DIR / "trend_lookback_stability.png"
    )
    plot_trend_rolling_ranges(
        trend_rolling, FIGURE_DIR / "trend_lookback_rolling_ranges.png"
    )
    plot_trend_era_heatmap(
        trend_eras, FIGURE_DIR / "trend_lookback_era_heatmap.png"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--print-summary", action="store_true")
    args = parser.parse_args()
    summary = run_research()
    if args.print_summary:
        print(json.dumps(summary, indent=2, default=str))
    else:
        print(f"Wrote crash-signal study outputs to {RESULT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

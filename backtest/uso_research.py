"""Validate the USO fair-value model against official NAVs and live trades.

Questions answered with data/uso/ caches (see fetch_uso_data.py):

1. Daily attribution: does "held CL months x roll weights + carry" reproduce
   the official NAV return, and in which periods did USO deviate from it?
2. Synchronous pricing: with the previous official NAV as anchor and live
   prices of the held contracts, how close is the fair value to USO trades?
3. Input choice: if only one product's price is known (front month, other
   months, Brent), how much tracking error does that add within a session?
4. Long run: how far does USO drift from the WTI spot price?

Outputs go to results/uso/.
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from uso_model import (
    DATA,
    DEFAULT_EXPENSE_RATIO,
    MARKET_TZ,
    ROOT,
    Anchor,
    anchor_from_uscf,
    fair_value,
    front_contract,
    holdings_after,
    load_roll_windows,
    roll_anchor,
)

OUT = ROOT / "results" / "uso"
TBILL = ROOT / "data" / "fred_dgs3mo.csv"
CONTRACT_COLUMN = re.compile(r"CL[FGHJKMNQUVXZ]\d{2}")
# Holding regimes; the 2020-04-16 start is USCF's 8-K on moving into later
# months, the 2023-12 end is where the two-contract fit becomes tight again.
ERAS = [
    ("2009-01-01", "2020-04-15", "benchmark_4day_pre2020"),
    ("2020-04-16", "2023-11-30", "multi_month_2020_2023"),
    ("2023-12-01", "2025-12-31", "benchmark_10day"),
    ("2026-01-01", "2099-12-31", "benchmark_5day_2026"),
]
DATA_QUALITY_SCREENED = {"Brent BZ=F"}
SEGMENTS = [("09:30", "09:59", "open_30min"), ("10:00", "14:29", "midday"), ("14:30", "15:59", "after_settlement")]


def era_of(day: pd.Timestamp) -> str:
    for start, end, label in ERAS:
        if pd.Timestamp(start) <= day <= pd.Timestamp(end):
            return label
    return "pre_2009"


def describe(values: pd.Series) -> dict:
    values = values.dropna()
    absolute = values.abs()
    return {
        "n": int(len(values)),
        "mean_bp": round(float(values.mean()), 2),
        "std_bp": round(float(values.std()), 2),
        "median_abs_bp": round(float(absolute.median()), 2),
        "p90_abs_bp": round(float(absolute.quantile(0.90)), 2),
        "p95_abs_bp": round(float(absolute.quantile(0.95)), 2),
        "max_abs_bp": round(float(absolute.max()), 2),
        "share_within_5bp": round(float((absolute <= 5).mean()), 4),
    }


# ------------------------------------------------------------------ inputs


def load_inputs() -> dict:
    nav = pd.read_csv(DATA / "uso_nav_history.csv", index_col=0, parse_dates=True)
    eia = pd.read_csv(DATA / "eia_wti_futures.csv", index_col=0, parse_dates=True)
    yahoo = pd.read_csv(DATA / "yahoo_daily.csv", index_col=0, parse_dates=True)
    tbill = pd.read_csv(TBILL, index_col=0, parse_dates=True).iloc[:, 0]
    tbill = pd.to_numeric(tbill, errors="coerce").ffill() / 100.0
    return {"nav": nav, "eia": eia, "yahoo": yahoo, "tbill": tbill, "windows": load_roll_windows()}


def settlement_table(eia: pd.DataFrame, yahoo: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Daily settlement by contract code: EIA months 1-4, then Yahoo."""
    records = {}
    for day, row in eia[["c1", "c2", "c3", "c4"]].dropna(how="all").iterrows():
        front = front_contract(day)
        for offset, column in enumerate(["c1", "c2", "c3", "c4"]):
            if np.isfinite(row[column]):
                records[(day, front.shift(offset).code)] = float(row[column])
    table = pd.Series(records).unstack()
    listed = yahoo[[c for c in yahoo.columns if CONTRACT_COLUMN.fullmatch(c)]]
    yahoo_front = pd.Series(
        {(day, front_contract(day).code): float(v) for day, v in yahoo["CL=F"].dropna().items()}
    ).unstack()
    overlap = yahoo_front.stack().dropna().to_frame("yahoo").join(
        table.stack().dropna().to_frame("eia"), how="inner"
    )
    checks = {
        "eia_vs_yahoo_front_overlap_days": int(len(overlap)),
        "eia_vs_yahoo_front_max_abs_diff": round(float((overlap["yahoo"] - overlap["eia"]).abs().max()), 4)
        if len(overlap) else None,
    }
    table = table.combine_first(listed).combine_first(yahoo_front).sort_index()
    return table, checks


def net_carry(tbill: pd.Series, day: pd.Timestamp) -> float:
    return float(tbill.asof(day)) - DEFAULT_EXPENSE_RATIO


# ------------------------------------------------------ 1. daily attribution


def daily_attribution(inputs: dict, settles: pd.DataFrame) -> pd.DataFrame:
    nav = inputs["nav"]["nav_adj"]
    dates = nav.index.intersection(settles.dropna(how="all").index)
    rows = []
    for d0, d in zip(dates[:-1], dates[1:]):
        weights = holdings_after(d0, inputs["windows"])
        codes = [c.code for c in weights]
        s0, s1 = settles.loc[d0].reindex(codes), settles.loc[d].reindex(codes)
        if s0.isna().any() or s1.isna().any() or (s0 <= 0).any():
            continue
        bench = sum(w * (s1[c.code] / s0[c.code] - 1.0) for c, w in weights.items())
        days = (d - d0).days
        carry = net_carry(inputs["tbill"], d0) * days / 365.0
        nav_ret = nav.loc[d] / nav.loc[d0] - 1.0
        rows.append({
            "date": d, "prev": d0, "calendar_days": days, "era": era_of(d),
            "holdings": " ".join(f"{c.code}:{w:.2f}" for c, w in weights.items()),
            "nav_ret": nav_ret, "bench_ret": bench, "carry": carry,
            "resid_bp": (nav_ret - bench - carry) * 1e4,
        })
    table = pd.DataFrame(rows).set_index("date")
    # USCF's history has a few bad NAV prints: an unchanged value caught up the
    # next day, and short runs where the NAV repeats the previous day's move.
    stale = (table["nav_ret"] == 0) & (table["bench_ret"].abs() > 0.001)
    previous_move = table["bench_ret"].shift(1) + table["carry"]
    lagged = (table["resid_bp"].abs() > 20) & ((table["nav_ret"] - previous_move).abs() * 1e4 < 5)
    table["nav_glitch"] = stale | stale.shift(1, fill_value=False) | lagged
    return table


def era_summary(attribution: pd.DataFrame) -> pd.DataFrame:
    clean = attribution[~attribution["nav_glitch"]]
    rows = []
    for _, _, label in ERAS:
        part = clean[clean["era"] == label]
        if len(part):
            rows.append({"era": label, "first": part.index.min().date(), "last": part.index.max().date(),
                         **describe(part["resid_bp"])})
    beta_rows = []
    for _, _, label in ERAS:
        part = clean[clean["era"] == label]
        if len(part) > 20:
            x = part["bench_ret"].values
            y = (part["nav_ret"] - part["carry"]).values
            beta_rows.append(float(np.dot(x, y) / np.dot(x, x)))
        else:
            beta_rows.append(np.nan)
    table = pd.DataFrame(rows).set_index("era")
    table["beta_to_benchmark"] = [round(b, 4) for b in beta_rows[: len(table)]]
    table["nav_glitch_days_excluded"] = [
        int(attribution[(attribution["era"] == label)]["nav_glitch"].sum()) for label in table.index
    ]
    return table


# ------------------------------------------------------ 2. intraday pricing


def session_ffill(frame: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Last traded price so far in the same session (never carried overnight)."""
    return frame.groupby(frame.index.date).ffill()


def intraday_contract_prices(interval: str, daily_front: pd.Series | None = None) -> tuple[pd.DataFrame, dict]:
    """Per-contract intraday closes; Yahoo CL=F bars mapped to their month.

    Yahoo's intraday CL=F switches to the next month two or three sessions
    before expiry, sometimes in the middle of a session.  Each CL=F bar that
    equals a listed contract's bar takes that label; the remaining bars belong
    to an expired (unlisted) month: the unlisted one of the exchange front
    month and the month after it, or, if both are unlisted, the one whose
    14:25 bar agrees with that day's front settlement.
    """
    raw = pd.read_csv(DATA / f"intraday_{interval}.csv", index_col=0)
    raw.index = pd.to_datetime(raw.index, utc=True).tz_convert(MARKET_TZ)
    if daily_front is None:
        daily_front = pd.read_csv(DATA / "yahoo_daily.csv", index_col=0, parse_dates=True)["CL=F"].dropna()
    listed = [c for c in raw.columns if CONTRACT_COLUMN.fullmatch(c)]
    prices = raw[listed].copy()
    listed_last = session_ffill(raw[listed])
    identity = {}
    front_bars = raw["CL=F"].dropna()
    for day, bars in front_bars.groupby(front_bars.index.date):
        day = pd.Timestamp(day)
        labels = pd.Series(None, index=bars.index, dtype=object)
        for code in listed:
            same = (bars - listed_last.loc[bars.index, code]).abs() < 0.005
            labels[same & labels.isna()] = code
        rest = labels.isna()
        if rest.any():
            front = front_contract(day)
            unlisted = [c.code for c in (front, front.shift(1)) if c.code not in listed]
            if len(unlisted) == 1:
                labels[rest] = unlisted[0]
            else:
                near_settle = bars[rest].between_time("14:20", "14:29")
                if day in daily_front.index and len(near_settle):
                    gap = abs(near_settle.iloc[-1] / daily_front.loc[day] - 1.0)
                    labels[rest] = front.code if gap < 0.004 else front.shift(1).code
        identity[str(day.date())] = "+".join(dict.fromkeys(labels.dropna()))
        for code, part in bars.groupby(labels):
            if code not in prices:
                prices[code] = np.nan
            prices.loc[part.index, code] = prices.loc[part.index, code].fillna(part)
    prices["USO"] = raw["USO"]
    prices["BZ=F"] = raw["BZ=F"]
    prices["CL=F"] = raw["CL=F"]
    return prices.sort_index(), identity


def intraday_fair_values(inputs: dict, settles: pd.DataFrame, interval: str) -> pd.DataFrame:
    prices, _ = intraday_contract_prices(interval)
    live = session_ffill(prices)
    nav = inputs["nav"]["nav_adj"]
    windows = inputs["windows"]
    uso = prices["USO"].dropna()
    rows = []
    for day, bars in uso.groupby(uso.index.date):
        day = pd.Timestamp(day)
        previous = nav.index[nav.index < day]
        if day not in nav.index or not len(previous):
            continue
        d0 = previous[-1]
        carry = net_carry(inputs["tbill"], d0)
        weights = holdings_after(d0, windows)
        codes = {c: c.code for c in weights}
        if any(pd.isna(settles.at[d0, code]) if code in settles.columns else True for code in codes.values()):
            continue
        anchor0 = Anchor(d0, float(nav.loc[d0]), {c: float(settles.at[d0, k]) for c, k in codes.items()}, weights)
        todays = holdings_after(day, windows)
        needed = set(todays) | set(weights)
        if day not in settles.index or any(c.code not in settles.columns or pd.isna(settles.at[day, c.code])
                                           for c in needed):
            continue
        anchor1 = roll_anchor(anchor0, day, {c: float(settles.at[day, c.code]) for c in needed}, windows, carry)
        roll_day = len(weights) > 1 or set(todays) != set(weights)
        for stamp, price in bars.items():
            after = (stamp.hour, stamp.minute) >= (14, 30)
            anchor = anchor1 if after else anchor0
            quotes = {c: live.at[stamp, c.code] for c in anchor.weights}
            if any(pd.isna(v) for v in quotes.values()):
                continue
            value = fair_value(anchor, quotes, on=day, net_carry=carry)
            rows.append({"time": stamp, "session": day, "uso": price, "fair": value,
                         "premium_bp": (price / value - 1.0) * 1e4, "roll_day": roll_day,
                         "anchor": "today_settlement" if after else "prev_nav"})
    table = pd.DataFrame(rows).set_index("time")
    minutes = table.index.hour * 60 + table.index.minute
    table["segment"] = np.select(
        [minutes < 600, minutes < 14 * 60 + 30], ["open_30min", "midday"], default="after_settlement"
    )
    return table


def intraday_summary(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for interval, table in tables.items():
        rows.append({"interval": interval, "subset": "all", **describe(table["premium_bp"]),
                     "sessions": table["session"].nunique(),
                     "first": table["session"].min().date(), "last": table["session"].max().date()})
        for _, _, segment in SEGMENTS:
            part = table[table["segment"] == segment]
            rows.append({"interval": interval, "subset": segment, **describe(part["premium_bp"])})
        for flag, name in [(True, "roll_days"), (False, "non_roll_days")]:
            part = table[table["roll_day"] == flag]
            if len(part):
                rows.append({"interval": interval, "subset": name, **describe(part["premium_bp"]),
                             "sessions": part["session"].nunique()})
    return pd.DataFrame(rows)


def official_premium(inputs: dict, fair5: pd.DataFrame) -> pd.DataFrame:
    """USO 4 p.m. close vs 2:30 p.m. NAV, next to the model at the last bar."""
    nav = inputs["nav"]["nav_adj"]
    close = inputs["yahoo"]["USO"].dropna()
    last_bar = fair5.groupby("session").tail(1).set_index("session")
    table = pd.DataFrame({
        "usoclose": close.reindex(last_bar.index),
        "nav_230pm": nav.reindex(last_bar.index),
        "model_premium_last_bar_bp": last_bar["premium_bp"],
    })
    table["official_premium_bp"] = (table["usoclose"] / table["nav_230pm"] - 1.0) * 1e4
    return table.dropna()


# ------------------------------------------------------- 3. input choice


def input_tracking(inputs: dict, interval: str = "5m") -> pd.DataFrame:
    """Within-session error of USO vs one input, both measured from 09:30."""
    prices, _ = intraday_contract_prices(interval)
    live = session_ffill(prices)
    windows = inputs["windows"]
    nav = inputs["nav"]["nav_adj"]
    uso = prices["USO"].dropna()
    paths, excluded = {}, {}
    for day, bars in uso.groupby(uso.index.date):
        day = pd.Timestamp(day)
        previous = nav.index[nav.index < day]
        if not len(previous):
            continue
        weights = holdings_after(previous[-1], windows)
        front = front_contract(day)
        inputs_today = {
            "USO holdings (exact months)": {c.code: w for c, w in weights.items()},
            "Month 1 (front)": {front.code: 1.0},
            "Month 2": {front.shift(1).code: 1.0},
            "Month 3": {front.shift(2).code: 1.0},
            "Month 4": {front.shift(3).code: 1.0},
            "Yahoo CL=F": {"CL=F": 1.0},
            "Brent BZ=F": {"BZ=F": 1.0},
        }
        base_time = bars.index[0]
        if (base_time.hour, base_time.minute) != (9, 30):
            continue
        u = bars / bars.iloc[0] - 1.0
        exact = None
        for name, basket in inputs_today.items():
            if any(code not in live.columns for code in basket):
                continue
            level = sum(w * live.loc[bars.index, code] / live.at[base_time, code] for code, w in basket.items())
            if exact is None:
                exact = level
            elif name in DATA_QUALITY_SCREENED and level.pct_change().corr(exact.pct_change()) < 0.8:
                # Yahoo's stitched BZ=F bars jump between contracts on some
                # sessions; skipping them can only flatter the Brent proxy.
                excluded[name] = excluded.get(name, 0) + 1
                continue
            p = level - 1.0
            frame = pd.DataFrame({"u": u.values, "p": p.values, "session": day}, index=bars.index).dropna()
            paths.setdefault(name, []).append(frame.iloc[1:])
    rows = []
    for name, frames in paths.items():
        frame = pd.concat(frames)
        beta = float((frame["u"] * frame["p"]).sum() / (frame["p"] ** 2).sum())
        err1 = (frame["u"] - frame["p"]) * 1e4
        errb = (frame["u"] - beta * frame["p"]) * 1e4
        close_err = err1.groupby(frame["session"]).last()
        rows.append({
            "input": name, "sessions": frame["session"].nunique(), "bars": len(frame),
            "sessions_excluded_bad_data": excluded.get(name, 0),
            "beta_fitted": round(beta, 3),
            "std_bp_beta1": round(float(err1.std()), 2),
            "p95_abs_bp_beta1": round(float(err1.abs().quantile(0.95)), 2),
            "std_bp_beta_fitted": round(float(errb.std()), 2),
            "close_std_bp_beta1": round(float(close_err.std()), 2),
            "r2": round(float(1.0 - errb.var() / (frame["u"] * 1e4).var()), 4),
        })
    return pd.DataFrame(rows).sort_values("std_bp_beta1")


def naive_front_anchor_trap(inputs: dict, settles: pd.DataFrame) -> pd.DataFrame:
    """Fair value from Yahoo CL=F intraday anchored on Yahoo CL=F daily settles.

    Yahoo switches the intraday CL=F series to the next month a few sessions
    before expiry while the daily series switches on expiry, so the ratio mixes
    two contracts for those sessions.
    """
    prices, identity = intraday_contract_prices("5m")
    nav = inputs["nav"]["nav_adj"]
    daily_front = inputs["yahoo"]["CL=F"].dropna()
    uso = prices["USO"].dropna()
    live = session_ffill(prices["CL=F"])
    rows = []
    for day, bars in uso.groupby(uso.index.date):
        day = pd.Timestamp(day)
        previous = nav.index[nav.index < day]
        if not len(previous) or previous[-1] not in daily_front.index:
            continue
        d0 = previous[-1]
        fair = nav.loc[d0] * live.loc[bars.index] / daily_front.loc[d0]
        premium = (bars / fair - 1.0) * 1e4
        rows.append({"session": day.date(), "yahoo_intraday_clf": identity.get(str(day.date())),
                     "daily_front": front_contract(d0).code, "mean_error_bp": round(float(premium.mean()), 1)})
    return pd.DataFrame(rows)


def lead_lag(inputs: dict, settles: pd.DataFrame, max_lag: int = 3) -> pd.DataFrame:
    """Correlation of 1-minute USO returns with basket returns shifted by k minutes."""
    prices, _ = intraday_contract_prices("1m")
    live = session_ffill(prices)
    nav = inputs["nav"]["nav_adj"]
    rows = []
    frames = []
    for day, bars in prices["USO"].dropna().groupby(prices["USO"].dropna().index.date):
        day = pd.Timestamp(day)
        previous = nav.index[nav.index < day]
        weights = holdings_after(previous[-1], inputs["windows"])
        basket = sum(w * np.log(live.loc[bars.index, c.code]) for c, w in weights.items())
        frame = pd.DataFrame({"uso": np.log(bars).diff(), "basket": basket.diff()}).dropna()
        frames.append(frame)
    for lag in range(-max_lag, max_lag + 1):
        pairs = pd.concat([f.assign(shifted=f["basket"].shift(lag)) for f in frames]).dropna()
        rows.append({"basket_shift_minutes": lag, "corr": round(float(pairs["uso"].corr(pairs["shifted"])), 4)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------- 4. long run


def long_run(inputs: dict) -> tuple[pd.DataFrame, dict]:
    nav = inputs["nav"]["nav_adj"]
    spot = inputs["eia"]["spot"].dropna()
    common = nav.index.intersection(spot.index)
    nav, spot = nav.loc[common], spot.loc[common]

    def calendar_returns(series: pd.Series) -> pd.Series:
        year_end = series.groupby(series.index.year).last()
        base = year_end.shift(1)
        base.iloc[0] = series.iloc[0]
        return year_end / base - 1.0

    yearly = pd.DataFrame({"uso_nav_return": calendar_returns(nav), "wti_spot_return": calendar_returns(spot)})
    yearly["difference"] = yearly["uso_nav_return"] - yearly["wti_spot_return"]
    years = (common[-1] - common[0]).days / 365.25
    totals = {
        "start": str(common[0].date()), "end": str(common[-1].date()),
        "uso_nav_start": round(float(nav.iloc[0]), 2), "uso_nav_end": round(float(nav.iloc[-1]), 2),
        "wti_spot_start": round(float(spot.iloc[0]), 2), "wti_spot_end": round(float(spot.iloc[-1]), 2),
        "uso_total_return": round(float(nav.iloc[-1] / nav.iloc[0] - 1.0), 4),
        "wti_spot_total_return": round(float(spot.iloc[-1] / spot.iloc[0] - 1.0), 4),
        "uso_cagr": round(float((nav.iloc[-1] / nav.iloc[0]) ** (1 / years) - 1.0), 4),
        "wti_spot_cagr": round(float((spot.iloc[-1] / spot.iloc[0]) ** (1 / years) - 1.0), 4),
    }
    return yearly.round(4), totals


# ------------------------------------------------------------ 5. snapshot


def current_snapshot(windows) -> dict:
    snapshots = sorted(DATA.glob("uscf_snapshot_*.json"))
    if not snapshots:
        return {}
    payload = json.loads(snapshots[-1].read_text())
    anchor, info = anchor_from_uscf(payload["holdings"], payload["dailyprice"])
    upcoming = [w for w in windows if w.end > anchor.session][:2]
    return {
        "as_of": str(anchor.session.date()),
        "nav_per_share": anchor.nav,
        "weights": {c.code: round(w, 4) for c, w in anchor.weights.items()},
        "settles": {c.code: s for c, s in anchor.settles.items()},
        "uso_per_dollar_of_contract": {c.code: round(anchor.nav / s, 6) for c, s in anchor.settles.items()},
        "futures_share_of_nav": round(info["futures_share_of_nav"], 4),
        "swap_share_of_nav": round(info["swap_share_of_nav"], 4),
        "market_close": info["market_close"],
        "official_premium_pct": payload["dailyprice"].get("premiumpercent"),
        "next_rolls": [{"begin": str(w.begin.date()), "end": str(w.end.date()),
                        "from": w.first.code, "to": w.second.code, "sessions": len(w.sessions)} for w in upcoming],
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    inputs = load_inputs()
    settles, checks = settlement_table(inputs["eia"], inputs["yahoo"])

    attribution = daily_attribution(inputs, settles)
    attribution.to_csv(OUT / "daily_attribution.csv", float_format="%.8g")
    eras = era_summary(attribution)
    eras.to_csv(OUT / "era_summary.csv")
    print(eras.to_string())

    fair5 = intraday_fair_values(inputs, settles, "5m")
    fair1 = intraday_fair_values(inputs, settles, "1m")
    fair5.to_csv(OUT / "intraday_5m.csv", float_format="%.6f")
    fair1.to_csv(OUT / "intraday_1m.csv", float_format="%.6f")
    summary = intraday_summary({"5m": fair5, "1m": fair1})
    summary.to_csv(OUT / "intraday_summary.csv", index=False)
    print(summary.to_string())

    premium = official_premium(inputs, fair5)
    premium.to_csv(OUT / "official_premium.csv", float_format="%.4f")
    tracking = input_tracking(inputs, "5m")
    tracking.to_csv(OUT / "input_tracking.csv", index=False)
    print(tracking.to_string())
    trap = naive_front_anchor_trap(inputs, settles)
    trap.dropna().to_csv(OUT / "yahoo_front_anchor_trap.csv", index=False)
    lags = lead_lag(inputs, settles)
    lags.to_csv(OUT / "lead_lag_1m.csv", index=False)
    print(lags.to_string())
    yearly, totals = long_run(inputs)
    yearly.to_csv(OUT / "long_run_yearly.csv")

    clean = attribution[~attribution["nav_glitch"]]
    recent = clean[clean.index >= "2026-07-22"]
    result = {
        "data_checks": checks,
        "daily_eras": json.loads(eras.to_json(orient="index", date_format="iso")),
        "daily_recent_exact_months": {"first": str(recent.index.min().date()), **describe(recent["resid_bp"])},
        "intraday": json.loads(summary.to_json(orient="records", date_format="iso")),
        "official_vs_model_close_premium": {
            "official_std_bp": round(float(premium["official_premium_bp"].std()), 1),
            "official_max_abs_bp": round(float(premium["official_premium_bp"].abs().max()), 1),
            "model_std_bp": round(float(premium["model_premium_last_bar_bp"].std()), 2),
            "sessions": int(len(premium)),
        },
        "input_tracking_5m": json.loads(tracking.to_json(orient="records")),
        "yahoo_front_anchor_trap_worst_bp": float(trap["mean_error_bp"].abs().max()),
        "lead_lag_1m": json.loads(lags.to_json(orient="records")),
        "long_run": totals,
        "current_snapshot": current_snapshot(inputs["windows"]),
    }
    (OUT / "summary.json").write_text(json.dumps(result, indent=1, default=str))
    print(json.dumps({k: result[k] for k in ["daily_recent_exact_months", "official_vs_model_close_premium",
                                            "yahoo_front_anchor_trap_worst_bp", "long_run", "current_snapshot"]},
                     indent=1, default=str))


if __name__ == "__main__":
    main()

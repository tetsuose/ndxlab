"""Export backtest results as site/data.json for the static dashboard."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import build_master
from market_schedule import is_last_trading_day, next_trading_day
from strategies import Params, dca, month_end_200_day_trend_signal, three_signal

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
SITE.mkdir(exist_ok=True)

STARTS = ["2000-01-01", "2005-01-01", "2010-01-01", "2015-01-01", "2020-01-01"]
END = "2026-06-30"


def monthly(s: pd.Series) -> list[list]:
    m = s.resample("ME").last().dropna()
    return [[d.strftime("%Y-%m"), round(float(v))] for d, v in m.items()]


def main() -> None:
    df, diag = build_master(end=END)

    out = {"end": END, "monthly_usd": 10000, "calibration": diag,
           "generated": pd.Timestamp.now().strftime("%Y-%m-%d"),
           "starts": {}}

    for start in STARTS:
        year = start[:4]
        r_qqq = dca(df, "qqq", start, END)
        r_tqqq = dca(df, "tqqq", start, END)
        r_sig = three_signal(df, start, END, Params())

        entry = {"strategies": {}, "curves": {}, "events": []}
        for key, r in [("qqq", r_qqq), ("tqqq", r_tqqq), ("signal", r_sig)]:
            m = r.metrics()
            entry["strategies"][key] = {
                "irr_pct": round(m["irr_pct"], 2),
                "mdd_pct": round(m["mdd_pct"], 2),
                "contributions": round(m["contributions"]),
                "terminal": round(m["terminal"]),
                "multiple": round(m["multiple"], 2),
                "vs_qqq": round(r.terminal / r_qqq.terminal, 2),
            }
            entry["curves"][key] = monthly(r.values)

        ev = r_sig.events
        acts = ev[ev.action.str.split().str[0].isin(["BIG_BOTTOM", "FAST_CRASH"])]
        entry["events"] = [
            {"date": d.strftime("%Y-%m"), "action": a.split()[0]}
            for d, a in acts.action.items()
        ]
        counts = ev.action.str.split().str[0].value_counts().to_dict()
        entry["action_counts"] = counts
        out["starts"][year] = entry

    # options matrix (produced by run_options.py), grouped for the site
    opt_csv = ROOT / "results" / "options_summary.csv"
    if opt_csv.exists():
        odf = pd.read_csv(opt_csv)
        fam = {
            "DCA QQQ": "基线", "DCA TQQQ": "基线",
            "备兑": "收益增强", "卖Put入场": "收益增强",
            "保护Put": "保险", "领口": "保险",
            "TQQQ+尾部对冲": "保险", "TQQQ+15%SQQQ": "保险",
            "LEAPS": "杠杆替代", "现金+": "杠杆替代",
        }
        def family(name):
            for k, v in fam.items():
                if name.startswith(k):
                    return v
            return "其他"
        avg = (odf.groupby("strategy")[["irr_pct", "mdd_pct", "multiple", "calmar"]]
               .mean().round(2).reset_index())
        avg["family"] = avg["strategy"].map(family)
        out["options"] = {
            "avg": avg.to_dict(orient="records"),
            "by_start": odf[["start", "strategy", "irr_pct", "mdd_pct", "multiple", "calmar"]]
                        .round(2).to_dict(orient="records"),
        }

    add_sim_and_tracker(out)

    comb_csv = ROOT / "results" / "combined_summary.csv"
    if comb_csv.exists():
        cdf = pd.read_csv(comb_csv)
        cavg = (cdf.groupby("strategy")[["irr_pct", "mdd_pct", "multiple", "calmar"]]
                .mean().round(2).reset_index())
        out["combined"] = {
            "avg": cavg.to_dict(orient="records"),
            "by_start": cdf[["start", "strategy", "irr_pct", "mdd_pct", "multiple", "calmar"]]
                        .round(2).to_dict(orient="records"),
        }

    (SITE / "data.json").write_text(json.dumps(out, ensure_ascii=False))
    print(f"wrote {SITE / 'data.json'} ({(SITE / 'data.json').stat().st_size / 1024:.0f} KB)")


def add_sim_and_tracker(out: dict) -> None:
    """Inputs for the month-end 200-day SMA entry-mix simulator.

    The reference entry preference is 75/25 QQQ/T-bills; it is restored only
    on initial entry or re-entry. The risk-off allocation is 0/100. The three
    legacy valuation/drawdown/volatility lamps remain observational.
    """
    from combined import P, add_rolling_signals
    from data import decision_days

    df, _ = build_master(end=None, cape_window_months=360)
    df = add_rolling_signals(df)
    last = df.index[-1]
    days = decision_days(df, "2000-01-01", str(last.date()))

    f_daily = (1.0 + df["tbill"]) ** (1 / 252)
    res_factor = []
    for i, d in enumerate(days):
        nxt = days[i + 1] if i + 1 < len(days) else last
        seg = f_daily.loc[(f_daily.index > d) & (f_daily.index <= nxt)]
        res_factor.append(float(seg.prod()))

    rows = df.loc[days]
    trend200 = month_end_200_day_trend_signal(df, days)
    n_low = ((rows["cape_pct"] < P["cape_cheap"]).astype(int)
             + (rows["dd2y"] < P["dd_deep"]).astype(int)
             + (rows["vix5"] > P["vix_panic"]).astype(int))
    out["sim"] = {
        "months": [d.strftime("%Y-%m-%d") for d in days],
        "qqq": [round(float(v), 4) for v in rows["qqq"]],
        "ndx": [round(float(v), 2) for v in rows["ndx"]],
        "res_factor": [round(v, 8) for v in res_factor],
        "trend200": [bool(value) for value in trend200["above"]],
        "params": {
            "w": 0.75,
            "trend_default_w": 0.75,
            "trend_lookback_days": 200,
            "trend_observation_frequency": "month_end",
            "trend_cost_bps": 10.0,
        },
    }

    lastrow = df.loc[days[-1]]
    if is_last_trading_day(last):
        # At the final close the new monthly observation is complete. Surface
        # it immediately for execution on the next exchange session, even
        # though that future session is not present in the price dataframe yet.
        tracker_day = next_trading_day(last)
        latest_trend = month_end_200_day_trend_signal(
            df, pd.DatetimeIndex([tracker_day])
        ).iloc[-1]
        previous_above = bool(trend200.iloc[-1]["above"])
    else:
        tracker_day = days[-1]
        latest_trend = trend200.iloc[-1]
        previous_above = (
            bool(trend200.iloc[-2]["above"]) if len(trend200) > 1 else None
        )
    out["tracker"] = {
        "as_of": str(last.date()),
        "decision_day": tracker_day.strftime("%Y-%m-%d"),
        "cape_pct": round(float(lastrow["cape_pct"]), 4),
        "dd2y": round(float(lastrow["dd2y"]), 4),
        "vix5": round(float(lastrow["vix5"]), 2),
        "crash25": round(float(lastrow["crash25"]), 4),
        "n_low": int(n_low.iloc[-1]),
        "trend200": {
            "signal_date": latest_trend["signal_date"].strftime("%Y-%m-%d"),
            "signal_month": latest_trend["signal_date"].strftime("%Y-%m"),
            "price": round(float(latest_trend["signal_price"]), 4),
            "sma": round(float(latest_trend["sma200"]), 4),
            "distance_pct": round(float(latest_trend["distance_pct"]), 6),
            "above": bool(latest_trend["above"]),
            "previous_above": previous_above,
            "entry_equity_weight": 0.75,
        },
        "flags": {
            "cape_cheap": bool(lastrow["cape_pct"] < P["cape_cheap"]),
            "dd_deep": bool(lastrow["dd2y"] < P["dd_deep"]),
            "vix_panic": bool(lastrow["vix5"] > P["vix_panic"]),
            "crash": bool(lastrow["crash25"] < P["crash"]),
            "expensive": bool((lastrow["cape_pct"] > P["cape_rich"]) and lastrow["near_hi2y"] > 0),
            "overheated": bool((lastrow["cape_pct"] > P["cape_bubble"]) or (lastrow["vix5"] < P["vix_calm"])),
        },
    }


if __name__ == "__main__":
    main()

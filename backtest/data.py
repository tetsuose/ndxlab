"""Assemble the master daily dataframe for backtests.

Columns (indexed by QQQ trading days):
  qqq       QQQ dividend-adjusted close (total-return proxy)
  tqqq      TQQQ dividend-adjusted close, back-extended before 2010-02-11
            with a calibrated synthetic 3x daily-leverage series
  ndx       Nasdaq-100 price index close (signal basis)
  vix       CBOE VIX close
  tbill     3-month T-bill yield (decimal, forward-filled)
  cape      Shiller CAPE, previous month's value (no lookahead)
  cape_pct  expanding percentile of CAPE within full history since 1871

Signal columns (5-day smoothed, see build_signals):
  vix5, dd (drawdown of smoothed NDX from its ATH), crash25
  (25-day return of smoothed NDX), near_high
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"


def _load_yahoo(name: str) -> pd.Series:
    df = pd.read_csv(DATA / name, parse_dates=["Date"], index_col="Date")
    s = pd.to_numeric(df["Adj Close"], errors="coerce").dropna()
    s.name = name
    return s


def load_raw() -> dict[str, pd.Series | pd.DataFrame]:
    qqq = _load_yahoo("yahoo_qqq.csv")
    tqqq = _load_yahoo("yahoo_tqqq.csv")
    sqqq = _load_yahoo("yahoo_sqqq.csv")
    ndx_df = pd.read_csv(DATA / "yahoo_ndx.csv", parse_dates=["Date"], index_col="Date")
    ndx = pd.to_numeric(ndx_df["Close"], errors="coerce").dropna()

    vix_df = pd.read_csv(DATA / "vix_cboe.csv", parse_dates=["DATE"], index_col="DATE")
    vix = pd.to_numeric(vix_df["CLOSE"], errors="coerce").dropna()

    tb_df = pd.read_csv(DATA / "fred_dgs3mo.csv", parse_dates=["observation_date"], index_col="observation_date")
    tbill = pd.to_numeric(tb_df["DGS3MO"], errors="coerce").dropna() / 100.0

    cape = pd.read_csv(DATA / "shiller_cape.csv", parse_dates=["Date"], index_col="Date")["CAPE"]
    return {"qqq": qqq, "tqqq": tqqq, "sqqq": sqqq, "ndx": ndx, "vix": vix,
            "tbill": tbill, "cape": cape}


def calibrate_synthetic_lev(ndx: pd.Series, fund: pd.Series, tbill: pd.Series,
                            beta: float = 3.0) -> tuple[pd.Series, dict]:
    """Back-extend TQQQ before its 2010-02-11 inception.

    Model: r_syn = 3 * r_ndx + a + b * (tbill / 252)
    a, b are fitted by least squares on the real-TQQQ overlap. Economically
    a ~ -(expense ratio)/252 plus the average dividend pickup (TQQQ swaps earn
    the total return while NDX here is a price index), and b ~ -2 (the fund
    borrows 2x at short rates).

    Returns the spliced full-history series and calibration diagnostics.
    """
    r_ndx = ndx.pct_change()
    r_fund = fund.pct_change()
    tb_daily = tbill.reindex(ndx.index).ffill() / 252.0

    overlap = r_fund.dropna().index.intersection(r_ndx.dropna().index)
    y = (r_fund - beta * r_ndx).loc[overlap]
    x = tb_daily.loc[overlap]
    X = np.column_stack([np.ones(len(x)), x.values])
    coef, *_ = np.linalg.lstsq(X, y.values, rcond=None)
    a, b = float(coef[0]), float(coef[1])

    r_syn = (beta * r_ndx + a + b * tb_daily).dropna()

    # Diagnostics on the overlap: does the synthetic track the real fund?
    syn_overlap = (1.0 + r_syn.loc[overlap]).cumprod()
    real_overlap = (1.0 + r_fund.loc[overlap]).cumprod()
    diag = {
        "a_daily": a,
        "b_tbill": b,
        "implied_annual_drag_pct": -(a * 252) * 100,
        "corr_daily": float(r_syn.loc[overlap].corr(r_fund.loc[overlap])),
        "overlap_terminal_ratio_syn_over_real": float(syn_overlap.iloc[-1] / real_overlap.iloc[-1]),
        "overlap_years": len(overlap) / 252,
    }

    # Splice: walk the synthetic returns backwards from TQQQ's first real value.
    first_real = fund.index[0]
    pre_dates = r_syn.index[r_syn.index < first_real]
    v = fund.iloc[0]
    back = {}
    for d, r in zip(pre_dates[::-1], r_syn.loc[pre_dates][::-1]):
        v = v / (1.0 + r)
        back[d] = v
    spliced = pd.concat([pd.Series(back).sort_index(), fund])
    spliced.name = fund.name
    return spliced, diag


def build_master(end: str | None = "2026-06-30", cape_window_months: int | None = None,
                 smooth: int = 5) -> tuple[pd.DataFrame, dict]:
    """cape_window_months=None -> expanding percentile since 1871;
    e.g. 360 -> rolling 30-year percentile. smooth=1 -> raw daily signals.
    end=None -> all available data (live-tracking mode)."""
    raw = load_raw()
    qqq, ndx, vix, tbill, cape = raw["qqq"], raw["ndx"], raw["vix"], raw["tbill"], raw["cape"]

    tqqq_full, diag = calibrate_synthetic_lev(ndx, raw["tqqq"], tbill, beta=3.0)
    sqqq_full, diag_s = calibrate_synthetic_lev(ndx, raw["sqqq"], tbill, beta=-3.0)
    diag = {"tqqq": diag, "sqqq": diag_s}

    idx = qqq.index if end is None else qqq.index[qqq.index <= pd.Timestamp(end)]
    df = pd.DataFrame(index=idx)
    df["qqq"] = qqq
    df["tqqq"] = tqqq_full.reindex(idx)
    df["sqqq"] = sqqq_full.reindex(idx)
    df["ndx"] = ndx.reindex(idx).ffill()
    df["vix"] = vix.reindex(idx).ffill()
    df["tbill"] = tbill.reindex(idx).ffill()

    # CAPE: use the PREVIOUS month's value to avoid same-month lookahead.
    cape_m = cape.sort_index()
    pct = lambda x: (x <= x.iloc[-1]).mean()  # noqa: E731
    if cape_window_months:
        cape_pct_m = cape_m.rolling(cape_window_months, min_periods=120).apply(pct)
    else:
        cape_pct_m = cape_m.expanding().apply(pct)
    df["cape"] = cape_m.shift(1).reindex(idx, method="ffill")
    df["cape_pct"] = cape_pct_m.shift(1).reindex(idx, method="ffill")

    df = build_signals(df, smooth=smooth)
    return df, diag


def build_signals(df: pd.DataFrame, smooth: int = 5) -> pd.DataFrame:
    """Smoothed signal series, shifted 1 day so a decision on day t only
    uses information through the close of day t-1."""
    ndx5 = df["ndx"].rolling(smooth).mean()
    vix5 = df["vix"].rolling(smooth).mean()
    ath = ndx5.cummax()

    sig = pd.DataFrame(index=df.index)
    sig["vix5"] = vix5
    sig["dd"] = ndx5 / ath - 1.0
    sig["crash25"] = ndx5 / ndx5.shift(25) - 1.0
    sig["near_high"] = ndx5 / ath >= 0.95
    sig = sig.shift(1)
    return pd.concat([df, sig], axis=1)


def decision_days(df: pd.DataFrame, start: str, end: str) -> pd.DatetimeIndex:
    """First trading day of each month in [start, end]."""
    idx = df.index[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]
    months = pd.Series(idx, index=idx).groupby([idx.year, idx.month]).first()
    return pd.DatetimeIndex(months.values)

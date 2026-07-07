"""Synthetic options market for QQQ, priced from VXN implied volatility.

There is no free historical option-chain data for 1999-2026, so option
strategies are backtested against MODEL prices:

  price = BlackScholes(S_unadjusted, K, T, r=DGS3MO, q=trailing div yield,
                       sigma = VXN + smirk(K/S))

- VXN is the CBOE Nasdaq-100 30-day implied volatility index (2001-01..now).
  Before 2001 it is proxied as VIX * median(VXN/VIX over 2001-2003).
- smirk: equity-index skew. Low strikes trade rich (puts as insurance),
  high strikes slightly cheap:
      K < S: +0.6 vol pt per 1% below spot, capped at +12 pts
      K > S: -0.15 vol pt per 1% above spot, floored at 0.75*ATM
  The engine is validated against the REAL CBOE BXN buy-write index
  (validate_bxn.py); the put wing is deliberately on the rich side so that
  insurance costs are not understated.
- Transaction costs: pay 103% of model when buying, receive 97% when selling.
- Positions are marked to model DAILY so drawdowns during crashes reflect
  hedge gains as they happen.

- Term structure: mean-reverting blend (tau=0.75y) between the VXN short
  anchor and its expanding historical mean — upward-sloping in calm markets,
  inverted in panics. See OptionsMarket.iv.

Simplifications (documented, applied identically to every strategy):
  - expiries fall on monthly decision days (no 3rd-Friday calendar)
  - cash settlement at expiry (economically equal to assignment)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"

SPREAD = 0.03          # half-spread as fraction of premium
SKEW_DOWN = 0.6        # vol pts per 1% below spot (in decimal: 0.006 per 1%)
SKEW_DOWN_CAP = 0.12   # +12 vol pts max
SKEW_UP = 0.15         # vol pts per 1% above spot
SKEW_UP_FLOOR = 0.75   # times ATM


def _norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def bs_price(S: float, K: float, T: float, r: float, q: float, sigma: float,
             kind: str) -> float:
    if T <= 0:
        return max(0.0, S - K) if kind == "call" else max(0.0, K - S)
    sq = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sq
    d2 = d1 - sq
    if kind == "call":
        return S * math.exp(-q * T) * _norm_cdf(d1) - K * math.exp(-r * T) * _norm_cdf(d2)
    return K * math.exp(-r * T) * _norm_cdf(-d2) - S * math.exp(-q * T) * _norm_cdf(-d1)


def smirk(atm: float, S: float, K: float) -> float:
    m = K / S - 1.0
    if m < 0:
        return atm + min(SKEW_DOWN_CAP, SKEW_DOWN * (-m))
    return max(atm * SKEW_UP_FLOOR, atm - SKEW_UP * m)


@dataclass
class OptionPos:
    kind: str            # 'call' | 'put'
    K: float             # strike in unadjusted-price terms
    expiry: pd.Timestamp
    n: float             # shares covered; >0 long, <0 short


class OptionsMarket:
    """Daily model prices for QQQ options on top of the master frame.

    atm_adjust: additive correction (decimal vol) applied to VXN to get the
    true ATM implied vol. VXN, like VIX, is a variance-swap-style index that
    sits above the ATM implied by roughly the skew premium. The value is
    CALIBRATED so that a synthetic replication of the CBOE BXN buy-write
    matches the real index's CAGR over 2009-2026 (see validate_bxn.py).
    """

    def __init__(self, master: pd.DataFrame, atm_adjust: float = -0.04):
        self.atm_adjust = atm_adjust
        qqq_raw = pd.read_csv(DATA / "yahoo_qqq.csv", parse_dates=["Date"], index_col="Date")
        close = pd.to_numeric(qqq_raw["Close"], errors="coerce")
        adj = pd.to_numeric(qqq_raw["Adj Close"], errors="coerce")
        idx = master.index

        self.spot = close.reindex(idx).ffill()          # unadjusted: strikes live here
        ratio = (adj / close).reindex(idx).ffill()
        self.divy = (np.log(ratio / ratio.shift(252))   # trailing 12m dividend yield
                     .clip(lower=0.0).fillna(0.005))
        self.r = master["tbill"]

        vxn = pd.read_csv(DATA / "yahoo_vxn.csv", parse_dates=["Date"], index_col="Date")
        vxn = pd.to_numeric(vxn["Close"], errors="coerce").dropna() / 100.0
        vix = master["vix"] / 100.0
        both = pd.concat([vxn, vix], axis=1, keys=["vxn", "vix"]).dropna()
        early = both.loc["2001":"2003"]
        self.vxn_vix_ratio = float((early["vxn"] / early["vix"]).median())
        iv = vxn.reindex(idx)
        proxy = vix * self.vxn_vix_ratio
        self.atm_iv = iv.fillna(proxy).ffill()
        # long-run anchor for the term structure: expanding mean (no lookahead)
        self.lr_iv = self.atm_iv.expanding(min_periods=60).mean().bfill()

    def iv(self, d: pd.Timestamp, K: float, T: float = 1 / 12) -> float:
        """Mean-reverting term structure: short end anchored at (VXN+adjust),
        converging toward the expanding historical mean with tau=0.75y.
        Calm markets -> upward-sloping long IV; panics -> inverted. Without
        this, 12-month options are priced several vol points too cheap and
        long-convexity strategies harvest a fictitious edge."""
        w = math.exp(-max(T, 0.0) / 0.75)
        anchor = float(self.atm_iv.loc[d]) + self.atm_adjust
        lr = float(self.lr_iv.loc[d]) + self.atm_adjust
        atm = max(0.05, w * anchor + (1 - w) * lr)
        return smirk(atm, float(self.spot.loc[d]), K)

    def model(self, d: pd.Timestamp, pos_kind: str, K: float, expiry: pd.Timestamp) -> float:
        T = (expiry - d).days / 365.0
        return bs_price(float(self.spot.loc[d]), K, T, float(self.r.loc[d]),
                        float(self.divy.loc[d]), self.iv(d, K, T), pos_kind)

    def trade_price(self, d: pd.Timestamp, kind: str, K: float, expiry: pd.Timestamp,
                    side: str) -> float:
        p = self.model(d, kind, K, expiry)
        return p * (1.0 + SPREAD) if side == "buy" else p * (1.0 - SPREAD)

    def settle(self, d: pd.Timestamp, pos: OptionPos) -> float:
        """Intrinsic value per share at expiry."""
        S = float(self.spot.loc[d])
        return max(0.0, S - pos.K) if pos.kind == "call" else max(0.0, pos.K - S)

    def mtm(self, d: pd.Timestamp, positions: list[OptionPos]) -> float:
        total = 0.0
        for p in positions:
            if d >= p.expiry:
                total += p.n * self.settle(min(d, p.expiry), p)
            else:
                total += p.n * self.model(d, p.kind, p.K, p.expiry)
        return total

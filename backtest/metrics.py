"""Performance metrics: XIRR (money-weighted annual return) and max drawdown."""

from __future__ import annotations

import pandas as pd


def xnpv(rate: float, cashflows: list[tuple[pd.Timestamp, float]]) -> float:
    t0 = cashflows[0][0]
    return sum(cf / (1.0 + rate) ** ((t - t0).days / 365.25) for t, cf in cashflows)


def xirr(cashflows: list[tuple[pd.Timestamp, float]]) -> float:
    """Money-weighted IRR for dated cashflows (negative = money in).

    Bisection on (-0.9999, 100); assumes exactly one sign change in NPV,
    which holds for DCA-style flows (all negative, one final positive).
    """
    lo, hi = -0.9999, 100.0
    f_lo = xnpv(lo, cashflows)
    f_hi = xnpv(hi, cashflows)
    if f_lo * f_hi > 0:
        raise ValueError("IRR not bracketed")
    for _ in range(200):
        mid = (lo + hi) / 2
        f_mid = xnpv(mid, cashflows)
        if abs(f_mid) < 1e-8:
            return mid
        if f_lo * f_mid < 0:
            hi = mid
        else:
            lo, f_lo = mid, f_mid
    return (lo + hi) / 2


def max_drawdown(values: pd.Series) -> float:
    """Max peak-to-trough drawdown of a value path (negative number)."""
    peak = values.cummax()
    return float((values / peak - 1.0).min())

"""Option-overlay strategies on monthly DCA portfolios.

All strategies share one runner: $10k contributed on the first trading day of
each month, cash earns the T-bill rate daily, option positions are marked to
model daily (see options.py). Expiries are aligned to decision days.

Income overlays (on QQQ DCA):
  covered_call(otm)        sell 1M calls on the full share position
  csp_entry(otm)           each month's contribution sells a 1M cash-secured
                           put; the cash (plus premium, minus assignment loss)
                           is invested at the next decision day regardless

Insurance overlays:
  protective_put(otm, tenor_m)   buy puts covering all shares, rolled
  collar(put_otm, call_otm)      protective put financed by short calls
  tqqq_tail_hedge(otm, coverage, tenor_m)
        DCA into TQQQ; every `tenor_m` months buy QQQ puts with notional =
        coverage x portfolio value. Hedge payoffs land in cash and are swept
        into TQQQ at the next monthly buy (crash proceeds buy the dip).
  sqqq_mix(w)              no options: monthly rebalance to w SQQQ / (1-w)
                           TQQQ, the "inverse-ETF as insurance" control group
"""

from __future__ import annotations

from typing import Callable

import pandas as pd

from data import decision_days
from options import OptionPos, OptionsMarket
from strategies import Result


class OverlayState:
    def __init__(self, mkt: OptionsMarket, asset_px: pd.Series):
        self.mkt = mkt
        self.px = asset_px          # total-return price of the equity leg
        self.shares = 0.0
        self.cash = 0.0
        self.positions: list[OptionPos] = []

    def equity(self, d) -> float:
        return self.shares * float(self.px.loc[d])

    def value(self, d) -> float:
        return self.equity(d) + self.cash + self.mkt.mtm(d, self.positions)

    def settle_expired(self, d) -> None:
        keep = []
        for p in self.positions:
            if d >= p.expiry:
                self.cash += p.n * self.mkt.settle(p.expiry, p)
            else:
                keep.append(p)
        self.positions = keep

    def buy_shares(self, d, dollars: float) -> None:
        if dollars > 0:
            self.shares += dollars / float(self.px.loc[d])
            self.cash -= dollars

    def ensure_cash(self, d, amount: float) -> None:
        """Sell shares if cash cannot cover `amount`."""
        short = amount - self.cash
        if short > 0:
            sell = min(short, self.equity(d))
            self.shares -= sell / float(self.px.loc[d])
            self.cash += sell

    # --- option trades (n in shares covered) ---
    def open_option(self, d, kind: str, K: float, expiry, n: float) -> None:
        side = "buy" if n > 0 else "sell"
        prem = self.mkt.trade_price(d, kind, K, expiry, side)
        cost = n * prem
        if cost > 0:
            self.ensure_cash(d, cost)
        self.cash -= cost
        self.positions.append(OptionPos(kind, K, expiry, n))


def run_overlay(df: pd.DataFrame, mkt: OptionsMarket, asset: str, start: str, end: str,
                on_month: Callable, name: str, monthly: float = 10_000.0) -> Result:
    days = decision_days(df, start, end)
    dayset = set(days)
    day_index = {d: i for i, d in enumerate(days)}
    idx = df.index[(df.index >= days[0]) & (df.index <= pd.Timestamp(end))]

    st = OverlayState(mkt, df[asset])
    flows: list[tuple[pd.Timestamp, float]] = []
    values = pd.Series(0.0, index=idx)

    for d in idx:
        st.cash *= (1.0 + float(df.at[d, "tbill"])) ** (1 / 252)
        if d in dayset:
            st.settle_expired(d)
            st.cash += monthly
            flows.append((d, -monthly))
            i = day_index[d]
            on_month(st, d, i, days)
        values.loc[d] = st.value(d)

    return Result(name, start, values, flows)


def _expiry(days, i: int, months: int):
    j = i + months
    return days[j] if j < len(days) else None


# ---------------------------------------------------------------- strategies

def covered_call(df, mkt, start, end, otm: float = 0.05) -> Result:
    def hook(st: OverlayState, d, i, days):
        st.buy_shares(d, st.cash)
        exp = _expiry(days, i, 1)
        if exp is not None and st.shares > 0:
            K = float(mkt.spot.loc[d]) * (1 + otm)
            st.open_option(d, "call", K, exp, -st.shares)
    return run_overlay(df, mkt, "qqq", start, end, hook, f"备兑 QQQ (卖{otm:.0%}OTM月度Call)")


def csp_entry(df, mkt, start, end, otm: float = 0.02, monthly: float = 10_000.0) -> Result:
    def hook(st: OverlayState, d, i, days):
        # invest everything except this month's put collateral
        st.buy_shares(d, max(0.0, st.cash - monthly))
        exp = _expiry(days, i, 1)
        if exp is not None:
            K = float(mkt.spot.loc[d]) * (1 - otm)
            st.open_option(d, "put", K, exp, -(monthly / K))
    return run_overlay(df, mkt, "qqq", start, end, hook, f"卖Put入场 QQQ ({otm:.0%}OTM)")


def protective_put(df, mkt, start, end, otm: float = 0.10, tenor_m: int = 3) -> Result:
    def hook(st: OverlayState, d, i, days):
        st.buy_shares(d, st.cash)
        if i % tenor_m == 0:
            # roll: drop remaining puts (sell at model bid), buy fresh cover
            for p in [p for p in st.positions if p.kind == "put" and p.n > 0]:
                st.cash += p.n * mkt.trade_price(d, "put", p.K, p.expiry, "sell")
                st.positions.remove(p)
            exp = _expiry(days, i, tenor_m)
            if exp is not None and st.shares > 0:
                K = float(mkt.spot.loc[d]) * (1 - otm)
                st.open_option(d, "put", K, exp, st.shares)
    return run_overlay(df, mkt, "qqq", start, end, hook,
                       f"保护Put QQQ ({otm:.0%}OTM/{tenor_m}月)")


def conditional_put(df, mkt, start, end, otm: float = 0.10, tenor_m: int = 3,
                    gate: str = "abs", thr: float = 0.17, pct_win: int = 756,
                    pct_thr: float = 0.20) -> Result:
    """Protective puts bought ONLY when implied vol is low (insurance is cheap).

    gate='abs' : buy/renew cover while VXN 5-day mean < thr (e.g. 17)
    gate='pct' : ... while VXN 5d is below its trailing 3y `pct_thr` percentile
    Existing puts are held to expiry either way (a vol spike after entry is
    exactly when they pay); cover simply is not renewed while vol is high.
    """
    vxn5 = mkt.atm_iv.rolling(5).mean().shift(1)
    if gate == "pct":
        rank = vxn5.rolling(pct_win, min_periods=252).rank(pct=True)

    def is_cheap(d) -> bool:
        if gate == "abs":
            v = vxn5.loc[d]
            return bool(v == v and v < thr)
        r = rank.loc[d]
        return bool(r == r and r < pct_thr)

    def hook(st: OverlayState, d, i, days):
        st.buy_shares(d, st.cash)
        have_put = any(p.kind == "put" and p.n > 0 for p in st.positions)
        if not have_put and is_cheap(d) and st.shares > 0:
            exp = _expiry(days, i, tenor_m)
            if exp is not None:
                K = float(mkt.spot.loc[d]) * (1 - otm)
                st.open_option(d, "put", K, exp, st.shares)

    tag = f"VXN<{thr * 100:.0f}" if gate == "abs" else f"VXN<{pct_thr:.0%}分位"
    return run_overlay(df, mkt, "qqq", start, end, hook,
                       f"低波才买Put ({tag}, {otm:.0%}OTM/{tenor_m}月)")


def collar(df, mkt, start, end, put_otm: float = 0.10, call_otm: float = 0.05) -> Result:
    def hook(st: OverlayState, d, i, days):
        st.buy_shares(d, st.cash)
        exp = _expiry(days, i, 1)
        if exp is not None and st.shares > 0:
            S = float(mkt.spot.loc[d])
            st.open_option(d, "call", S * (1 + call_otm), exp, -st.shares)
            st.open_option(d, "put", S * (1 - put_otm), exp, st.shares)
    return run_overlay(df, mkt, "qqq", start, end, hook,
                       f"领口 QQQ (P{put_otm:.0%}/C{call_otm:.0%})")


def tqqq_tail_hedge(df, mkt, start, end, otm: float = 0.15, coverage: float = 1.0,
                    tenor_m: int = 3) -> Result:
    def hook(st: OverlayState, d, i, days):
        if i % tenor_m == 0:
            for p in [p for p in st.positions if p.kind == "put" and p.n > 0]:
                st.cash += p.n * mkt.trade_price(d, "put", p.K, p.expiry, "sell")
                st.positions.remove(p)
            exp = _expiry(days, i, tenor_m)
            if exp is not None:
                V = st.value(d)
                S = float(mkt.spot.loc[d])
                n = coverage * V / S
                st.open_option(d, "put", S * (1 - otm), exp, n)
        st.buy_shares(d, st.cash)
    return run_overlay(df, mkt, "tqqq", start, end, hook,
                       f"TQQQ+尾部对冲 ({otm:.0%}OTM x{coverage:g})")


def leaps_dca(df, mkt, start, end, itm: float = 0.20, roll_m: int = 6,
              tenor_m: int = 12) -> Result:
    """DCA into deep-ITM 12-month calls as a TQQQ alternative.

    Leverage comes with a hard floor: the most a year can lose is the premium
    paid. Every `roll_m` months all calls are sold at model bid and the whole
    pool re-enters a fresh `tenor_m`-month call struck `itm` below spot; in
    between, contributions buy more of the standing strike. No equity leg.
    """
    state = {"K": None, "expiry": None}

    def hook(st: OverlayState, d, i, days):
        S = float(mkt.spot.loc[d])
        if i % roll_m == 0 or state["expiry"] is None:
            for p in list(st.positions):
                st.cash += p.n * mkt.trade_price(d, p.kind, p.K, p.expiry, "sell")
                st.positions.remove(p)
            exp = _expiry(days, i, tenor_m)
            if exp is None:
                return  # tail of the backtest: stay in cash
            state["K"], state["expiry"] = S * (1 - itm), exp
        prem = mkt.trade_price(d, "call", state["K"], state["expiry"], "buy")
        n = st.cash / prem
        st.positions.append(OptionPos("call", state["K"], state["expiry"], n))
        st.cash = 0.0

    return run_overlay(df, mkt, "qqq", start, end, hook,
                       f"LEAPS {itm:.0%}ITM Call定投 (12月期)")


def defended_leverage(df, mkt, start, end, call_frac: float = 0.30,
                      roll_m: int = 6, tenor_m: int = 12) -> Result:
    """T-bill cash + a small sleeve of 12-month ATM calls.

    Every `roll_m` months the whole book is marked, calls are sold, and
    `call_frac` of total value buys fresh ATM 12-month calls; the rest sits
    in cash. The option sleeve gives ~5-6x leverage on its slice (portfolio
    effective exposure ~call_frac*6) while the cash floor caps any 12-month
    loss near call_frac. The structurally-sound "LEAPS instead of TQQQ".
    """
    state = {"K": None, "expiry": None}

    def hook(st: OverlayState, d, i, days):
        S = float(mkt.spot.loc[d])
        if i % roll_m == 0 or state["expiry"] is None:
            for p in list(st.positions):
                st.cash += p.n * mkt.trade_price(d, p.kind, p.K, p.expiry, "sell")
                st.positions.remove(p)
            exp = _expiry(days, i, tenor_m)
            if exp is None:
                return
            state["K"], state["expiry"] = S, exp
            budget = st.cash * call_frac
        else:
            budget = 10_000.0 * call_frac  # keep contributions on target
        prem = mkt.trade_price(d, "call", state["K"], state["expiry"], "buy")
        n = min(budget, st.cash) / prem
        if n > 0:
            st.positions.append(OptionPos("call", state["K"], state["expiry"], n))
            st.cash -= n * prem

    return run_overlay(df, mkt, "qqq", start, end, hook,
                       f"现金+{call_frac:.0%} ATM Call (12月期)")


def sqqq_mix(df, start, end, w: float = 0.15, monthly: float = 10_000.0) -> Result:
    days = decision_days(df, start, end)
    dayset = set(days)
    idx = df.index[(df.index >= days[0]) & (df.index <= pd.Timestamp(end))]
    t_sh = s_sh = 0.0
    flows, values = [], pd.Series(0.0, index=idx)
    for d in idx:
        pt, ps = float(df.at[d, "tqqq"]), float(df.at[d, "sqqq"])
        if d in dayset:
            flows.append((d, -monthly))
            v = t_sh * pt + s_sh * ps + monthly
            t_sh, s_sh = v * (1 - w) / pt, v * w / ps
        values.loc[d] = t_sh * pt + s_sh * ps
    return Result(f"TQQQ+{w:.0%}SQQQ月度再平衡", start, values, flows)

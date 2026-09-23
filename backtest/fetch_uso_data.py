"""Download and cache the public data behind the USO fair-value study.

Sources (all free, no API key):
  - USCF fund website data API (ALPS marketing API; the site embeds a public
    read token): official daily NAV history, daily holdings, daily NAV/price
    record and the yearly roll-date CSVs.
  - EIA: NYMEX WTI futures contracts 1-4 daily settlements (RCLC1-RCLC4,
    discontinued after 2024-04-05) and the Cushing WTI spot price (RWTC).
  - Yahoo (yfinance): daily settlements of listed CL contracts, CL=F, BZ=F and
    USO; 5-minute (60 days) and 1-minute (7 days) bars.  Yahoo drops expired
    contracts and old intraday bars, so intraday files are merged with the
    existing cache instead of overwritten.

Everything is cached under data/uso/.  Re-run to refresh.
"""

from __future__ import annotations

import io
import json
import re
import time

import pandas as pd
import requests

from uso_model import DATA, MARKET_TZ, Contract, front_contract, parse_uscf_roll_csv

USCF_SITE = "https://www.uscfinvestments.com"
USCF_API = "https://secure.alpsinc.com/MarketingAPI/api/v1"
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
EIA_SERIES = {"c1": "RCLC1", "c2": "RCLC2", "c3": "RCLC3", "c4": "RCLC4", "spot": "RWTC"}
SPLIT_DATE = pd.Timestamp("2020-04-29")  # 1-for-8 reverse split effective before the open
SPLIT_RATIO = 8.0


def _save(df: pd.DataFrame, name: str) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA / name)
    print(f"  saved uso/{name}: {len(df)} rows [{df.index.min()} .. {df.index.max()}]")


# ------------------------------------------------------------------ USCF


def _uscf_token() -> str:
    page = requests.get(f"{USCF_SITE}/site-template/assets/javascript/api_key.php", headers=UA, timeout=30)
    page.raise_for_status()
    match = re.search(r"var token = '([^']+)'", page.text)
    if not match:
        raise RuntimeError("USCF page no longer embeds an API token")
    return match.group(1)


def _uscf_get(path: str, token: str) -> list | dict:
    response = requests.get(
        f"{USCF_API}/{path}",
        headers={**UA, "Authorization": f"Bearer {token}", "Referer": f"{USCF_SITE}/uso"},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()


def fetch_uscf_anchor_inputs(save: bool = True) -> tuple[list[dict], dict]:
    """Latest official holdings (post-settlement) and the matching NAV record."""
    token = _uscf_token()
    holdings = _uscf_get("holding/USO/full", token)
    dailyprice = _uscf_get("dailyprice/USO", token)[0]
    if save:
        as_of = pd.Timestamp(dailyprice["displaydate"]).date()
        DATA.mkdir(parents=True, exist_ok=True)
        path = DATA / f"uscf_snapshot_{as_of}.json"
        path.write_text(json.dumps({"dailyprice": dailyprice, "holdings": holdings}, indent=1))
        print(f"  saved uso/{path.name}")
    return holdings, dailyprice


def fetch_nav_history() -> pd.DataFrame:
    token = _uscf_token()
    rows = _uscf_get("historicalnav/USO/inception-today", token)[0]["USO"]
    nav = pd.DataFrame(rows)
    nav["date"] = pd.to_datetime(nav["date"]).dt.normalize()
    nav = nav.set_index("date").sort_index()[["value"]].rename(columns={"value": "nav"})
    # Split-adjusted series on the post-split share basis.
    nav["nav_adj"] = nav["nav"].where(nav.index >= SPLIT_DATE, nav["nav"] * SPLIT_RATIO)
    _save(nav, "uso_nav_history.csv")
    return nav


def fetch_roll_windows(first_year: int = 2020) -> pd.DataFrame:
    rows = []
    for year in range(first_year, pd.Timestamp.today().year + 1):
        url = f"{USCF_API}/Content/uscfinvestments/uscf-rolldates-commodities-{year}.csv"
        response = requests.get(url, headers=UA, timeout=30)
        if response.status_code != 200 or not response.content:
            print(f"  roll dates {year}: HTTP {response.status_code}, skipped")
            continue
        for window in parse_uscf_roll_csv(response.content.decode("latin-1")):
            rows.append({
                "begin": window.begin, "end": window.end, "sessions": len(window.sessions),
                "first": window.first.code, "second": window.second.code,
            })
    table = pd.DataFrame(rows).drop_duplicates("begin").set_index("begin").sort_index()
    _save(table, "uso_roll_windows.csv")
    return table


# ------------------------------------------------------------------- EIA


def fetch_eia() -> pd.DataFrame:
    columns = {}
    for name, series in EIA_SERIES.items():
        url = f"https://www.eia.gov/dnav/pet/hist_xls/{series}d.xls"
        response = requests.get(url, headers=UA, timeout=60)
        response.raise_for_status()
        sheet = pd.read_excel(io.BytesIO(response.content), sheet_name="Data 1", header=None, skiprows=3)
        values = pd.Series(sheet.iloc[:, 1].astype(float).values, index=pd.to_datetime(sheet.iloc[:, 0]))
        columns[name] = values
    table = pd.DataFrame(columns).loc["2006-01-01":]
    table.index.name = "date"
    _save(table, "eia_wti_futures.csv")
    return table


# ----------------------------------------------------------------- Yahoo


def _yahoo_history(symbol: str, **kwargs) -> pd.DataFrame:
    import yfinance as yf

    for attempt in range(3):
        try:
            bars = yf.Ticker(symbol).history(auto_adjust=False, **kwargs)
            return bars
        except Exception as exc:  # noqa: BLE001
            print(f"  yahoo {symbol} attempt {attempt + 1} failed: {exc}")
            time.sleep(3)
    return pd.DataFrame()


def _contract_range(start: pd.Timestamp, extra: int) -> list[Contract]:
    first, last = front_contract(start), front_contract(pd.Timestamp.today()).shift(extra)
    out, contract = [], first
    while contract <= last:
        out.append(contract)
        contract = contract.shift(1)
    return out


def fetch_yahoo_daily(years: int = 3) -> pd.DataFrame:
    start = pd.Timestamp.today().normalize() - pd.DateOffset(years=years)
    symbols = {"USO": "USO", "CL=F": "CL=F", "BZ=F": "BZ=F"}
    symbols.update({c.code: c.yahoo for c in _contract_range(start, 6)})
    closes = {}
    for name, symbol in symbols.items():
        bars = _yahoo_history(symbol, start=str(start.date()), interval="1d")
        if len(bars):
            index = bars.index.tz_localize(None).normalize() if bars.index.tz is not None else bars.index
            closes[name] = pd.Series(bars["Close"].values, index=index)
    table = pd.DataFrame(closes).sort_index()
    table.index.name = "date"
    _save(table, "yahoo_daily.csv")
    return table


def fetch_yahoo_intraday(interval: str, period: str) -> pd.DataFrame:
    """Regular-session bars (09:30-16:00 ET), merged into the existing cache."""
    start = pd.Timestamp.today().normalize() - pd.Timedelta(days=75)
    symbols = {"USO": "USO", "CL=F": "CL=F", "BZ=F": "BZ=F"}
    symbols.update({c.code: c.yahoo for c in _contract_range(start, 4)})
    closes = {}
    for name, symbol in symbols.items():
        bars = _yahoo_history(symbol, period=period, interval=interval, prepost=True)
        if len(bars):
            bars.index = bars.index.tz_convert(MARKET_TZ)
            closes[name] = bars["Close"].between_time("09:30", "15:59")
    fresh = pd.DataFrame(closes).sort_index()
    path = DATA / f"intraday_{interval}.csv"
    if path.exists():
        cached = pd.read_csv(path, index_col=0)
        cached.index = pd.to_datetime(cached.index, utc=True).tz_convert(MARKET_TZ)
        fresh = fresh.combine_first(cached)
    fresh.index.name = "time"
    _save(fresh, f"intraday_{interval}.csv")
    return fresh


def main() -> None:
    print("USCF snapshot / NAV history / roll windows")
    fetch_uscf_anchor_inputs()
    fetch_nav_history()
    fetch_roll_windows()
    print("EIA futures contracts 1-4 and spot")
    fetch_eia()
    print("Yahoo daily and intraday")
    fetch_yahoo_daily()
    fetch_yahoo_intraday("5m", "60d")
    fetch_yahoo_intraday("1m", "7d")


if __name__ == "__main__":
    main()

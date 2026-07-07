"""Download and cache all raw data needed for the NDX strategy backtests.

Sources (all free, no API key):
  - Stooq: QQQ, TQQQ, SQQQ daily OHLC (split-adjusted, NOT dividend-adjusted)
  - Yahoo (via yfinance): QQQ/TQQQ/SQQQ dividend-adjusted closes, ^NDX, ^VIX, ^IRX
  - CBOE: VIX history CSV (fallback for ^VIX)
  - FRED: DGS3MO (3-month T-bill, ammo-reserve interest)
  - Shiller: monthly CAPE (ie_data.xls, with multpl.com HTML table as fallback)

Everything is cached as CSV under data/. Re-run to refresh.
"""

from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import pandas as pd
import requests

DATA = Path(__file__).resolve().parent.parent / "data"
DATA.mkdir(exist_ok=True)

UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}


def save(df: pd.DataFrame, name: str) -> None:
    path = DATA / name
    df.to_csv(path)
    print(f"  saved {name}: {len(df)} rows [{df.index.min()} .. {df.index.max()}]")


def fetch_stooq(symbol: str, name: str) -> pd.DataFrame:
    url = f"https://stooq.com/q/d/l/?s={symbol}&i=d"
    r = requests.get(url, headers=UA, timeout=30)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text), parse_dates=["Date"], index_col="Date")
    save(df, name)
    return df


def fetch_yahoo(symbol: str, name: str, start: str = "1985-01-01") -> pd.DataFrame | None:
    import yfinance as yf

    for attempt in range(3):
        try:
            df = yf.download(symbol, start=start, auto_adjust=False, progress=False)
            if df is not None and len(df) > 0:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                save(df, name)
                return df
        except Exception as e:  # noqa: BLE001
            print(f"  yahoo {symbol} attempt {attempt + 1} failed: {e}")
        time.sleep(3)
    print(f"  yahoo {symbol}: GIVING UP")
    return None


def fetch_vix_cboe() -> pd.DataFrame:
    url = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
    r = requests.get(url, headers=UA, timeout=30)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df.columns = [c.strip().upper() for c in df.columns]
    df["DATE"] = pd.to_datetime(df["DATE"])
    df = df.set_index("DATE").sort_index()
    save(df, "vix_cboe.csv")
    return df


def fetch_fred(series: str, name: str) -> pd.DataFrame:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
    r = requests.get(url, headers=UA, timeout=30)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    date_col = df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()
    df[series] = pd.to_numeric(df[series], errors="coerce")
    save(df, name)
    return df


def fetch_shiller_cape() -> pd.DataFrame:
    """Shiller monthly CAPE.

    Primary: multpl.com monthly table (Shiller methodology, updated daily,
    1871..now). Fallback: Shiller's ie_data.xls (stale copies stop in 2023).
    """
    try:
        url = "https://www.multpl.com/shiller-pe/table/by-month"
        r = requests.get(url, headers=UA, timeout=30)
        r.raise_for_status()
        df = pd.read_html(io.StringIO(r.text))[0]
        df.columns = ["Date", "CAPE"]
        df["Date"] = pd.to_datetime(df["Date"], format="mixed")
        df["CAPE"] = pd.to_numeric(df["CAPE"], errors="coerce")
        # multpl's newest row is a mid-month daily value; snap it to month start
        df["Date"] = df["Date"].dt.to_period("M").dt.to_timestamp()
        df = df.dropna().drop_duplicates("Date").set_index("Date").sort_index()
        save(df, "shiller_cape.csv")
        return df
    except Exception as e:  # noqa: BLE001
        print(f"  multpl failed: {e}; falling back to ie_data.xls")

    xls_urls = [
        "http://www.econ.yale.edu/~shiller/data/ie_data.xls",
        "https://img1.wsimg.com/blobby/go/e5e77e0b-59d1-44d9-ab25-4763ac982e53/downloads/ie_data.xls",
    ]
    for url in xls_urls:
        try:
            r = requests.get(url, headers=UA, timeout=60)
            r.raise_for_status()
            raw = pd.read_excel(io.BytesIO(r.content), sheet_name="Data", skiprows=7)
            raw = raw.rename(columns=lambda c: str(c).strip())
            # Column "Date" like 2020.01, CAPE column usually named "CAPE" or unnamed
            cape_col = None
            for c in raw.columns:
                if "CAPE" in str(c).upper():
                    cape_col = c
                    break
            if cape_col is None:
                raise ValueError(f"CAPE column not found in {list(raw.columns)}")
            df = raw[["Date", cape_col]].dropna()
            df["Date"] = df["Date"].astype(float)
            year = df["Date"].astype(int)
            month = ((df["Date"] - year) * 100).round().astype(int).clip(1, 12)
            df.index = pd.to_datetime(dict(year=year, month=month, day=1))
            out = df[[cape_col]].rename(columns={cape_col: "CAPE"})
            out["CAPE"] = pd.to_numeric(out["CAPE"], errors="coerce")
            out = out.dropna()
            save(out, "shiller_cape.csv")
            return out
        except Exception as e:  # noqa: BLE001
            print(f"  shiller xls {url[:50]}... failed: {e}")

    # Fallback: multpl.com monthly table
    url = "https://www.multpl.com/shiller-pe/table/by-month"
    r = requests.get(url, headers=UA, timeout=30)
    r.raise_for_status()
    tables = pd.read_html(io.StringIO(r.text))
    df = tables[0]
    df.columns = ["Date", "CAPE"]
    df["Date"] = pd.to_datetime(df["Date"])
    df["CAPE"] = pd.to_numeric(df["CAPE"].astype(str).str.extract(r"([\d.]+)")[0], errors="coerce")
    df = df.dropna().set_index("Date").sort_index()
    save(df, "shiller_cape.csv")
    return df


def fetch_cboe_index(name: str, out: str) -> pd.DataFrame:
    url = f"https://cdn.cboe.com/api/global/us_indices/daily_prices/{name}_History.csv"
    r = requests.get(url, headers=UA, timeout=30)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df.columns = [c.strip().upper() for c in df.columns]
    df["DATE"] = pd.to_datetime(df["DATE"])
    df = df.set_index("DATE").sort_index()
    save(df, out)
    return df


def _safe(label: str, fn, *args) -> None:
    """Fetch failures must never kill a scheduled refresh: the repo keeps the
    previous CSVs, so stale-but-present beats crashed."""
    try:
        fn(*args)
    except Exception as e:  # noqa: BLE001
        print(f"  !! {label} refresh failed, keeping cached csv: {e}")


def main() -> None:
    print("== CBOE VIX ==")
    _safe("vix", fetch_vix_cboe)

    print("== CBOE VXN / BXN ==")
    _safe("vxn", fetch_cboe_index, "VXN", "vxn_cboe.csv")
    _safe("bxn", fetch_cboe_index, "BXN", "bxn_cboe.csv")

    print("== FRED 3M T-bill ==")
    _safe("fred", fetch_fred, "DGS3MO", "fred_dgs3mo.csv")

    print("== Shiller CAPE ==")
    _safe("cape", fetch_shiller_cape)

    print("== Yahoo (dividend-adjusted) ==")
    fetch_yahoo("QQQ", "yahoo_qqq.csv", start="1999-01-01")
    fetch_yahoo("TQQQ", "yahoo_tqqq.csv", start="2010-01-01")
    fetch_yahoo("SQQQ", "yahoo_sqqq.csv", start="2010-01-01")
    fetch_yahoo("^NDX", "yahoo_ndx.csv", start="1985-01-01")
    fetch_yahoo("^VXN", "yahoo_vxn.csv", start="1995-01-01")

    print("done.")


if __name__ == "__main__":
    sys.exit(main())

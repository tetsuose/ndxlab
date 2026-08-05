"""Fetch and cache the public data used by the U.S. equity crash-signal study.

The study deliberately uses monthly data and sources that can be downloaded
without credentials. Raw files and a retrieval manifest are written below
``data/crash_signal`` so a later run can be audited without contacting the
providers again.

Sources
-------
* Kenneth French Data Library: U.S. value-weight market return and 1m T-bill.
* FRED: Baa-Treasury spread, Treasury yields, unemployment, NFCI, recessions.
* Robert Shiller / multpl table: monthly CAPE history. The Shiller Yale file is
  retained as the methodological source; multpl is used for the current table
  because Yale's downloadable workbook currently ends in 2023.
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "crash_signal"
DATA_DIR.mkdir(parents=True, exist_ok=True)

USER_AGENT = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"
}

FRENCH_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Research_Data_Factors_CSV.zip"
)
FRENCH_DESCRIPTION = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/"
    "data_library/f-f_factors.html"
)
FRED_SERIES = {
    "BAA10YM": "Moody's Baa yield minus 10-year Treasury, monthly",
    "GS10": "10-year Treasury constant maturity yield, monthly",
    "TB3MS": "3-month Treasury bill secondary-market yield, monthly",
    "UNRATE": "U.S. unemployment rate, monthly",
    "NFCI": "Chicago Fed National Financial Conditions Index, weekly",
    "USREC": "NBER-based U.S. recession indicator, monthly",
}
FRED_TEMPLATE = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
MIN_FRED_END = pd.Timestamp("2026-06-01")
SHILLER_TABLE_URL = "https://www.multpl.com/shiller-pe/table/by-month"
SHILLER_METHOD_URL = "https://www.econ.yale.edu/~shiller/data.htm"


@dataclass(frozen=True)
class Download:
    content: bytes

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", errors="replace")


def _get(url: str, timeout: int = 120, attempts: int = 3) -> Download:
    """Download with curl.

    FRED occasionally stalls in this environment when urllib/requests negotiates
    the connection, while the system curl path is reliable. Keeping the fallback
    explicit also gives the command a hard wall-clock timeout.
    """
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            completed = subprocess.run(
                [
                    "curl",
                    "--location",
                    "--http1.1",
                    "--fail",
                    "--silent",
                    "--show-error",
                    "--max-time",
                    str(timeout),
                    url,
                ],
                check=True,
                capture_output=True,
            )
            return Download(completed.stdout)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            last_error = error
            if attempt + 1 < attempts:
                time.sleep(2**attempt)
    assert last_error is not None
    raise last_error


def fetch_fama_french() -> dict:
    response = _get(FRENCH_URL)
    archive = zipfile.ZipFile(io.BytesIO(response.content))
    member = archive.namelist()[0]
    text = archive.read(member).decode("utf-8", errors="replace")
    lines = text.splitlines()

    header_row = next(i for i, line in enumerate(lines) if line.startswith(",Mkt-RF"))
    data_lines: list[str] = [lines[header_row]]
    for line in lines[header_row + 1 :]:
        first_field = line.split(",", maxsplit=1)[0].strip()
        if len(first_field) != 6 or not first_field.isdigit():
            break
        data_lines.append(line)

    frame = pd.read_csv(io.StringIO("\n".join(data_lines)))
    frame = frame.rename(columns={frame.columns[0]: "yyyymm"})
    frame["date"] = pd.PeriodIndex(
        frame["yyyymm"].astype(str), freq="M"
    ).to_timestamp("M")
    frame = frame.set_index("date").drop(columns="yyyymm")
    frame.columns = [column.strip() for column in frame.columns]
    for column in frame.columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce") / 100.0
    frame = frame.dropna(subset=["Mkt-RF", "RF"]).sort_index()
    path = DATA_DIR / "fama_french_factors_monthly.csv"
    frame.to_csv(path, index_label="date")
    return {
        "id": "fama_french_factors_monthly",
        "url": FRENCH_URL,
        "description_url": FRENCH_DESCRIPTION,
        "rows": len(frame),
        "start": frame.index.min().date().isoformat(),
        "end": frame.index.max().date().isoformat(),
        "path": str(path.relative_to(ROOT)),
        "notes": "Market total return is Mkt-RF + RF; all values converted to decimals.",
    }


def fetch_fred(series: str, description: str) -> dict:
    url = FRED_TEMPLATE.format(series=series)
    response = _get(url)
    frame = pd.read_csv(io.StringIO(response.text))
    if frame.shape[1] != 2:
        raise ValueError(
            f"Unexpected FRED CSV layout for {series}: {frame.columns.tolist()}"
        )
    frame = frame.rename(columns={frame.columns[0]: "date", frame.columns[1]: series})
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame[series] = pd.to_numeric(frame[series], errors="coerce")
    frame = frame.dropna(subset=["date", series]).set_index("date").sort_index()
    if frame.index.max() < MIN_FRED_END:
        raise ValueError(
            f"Incomplete FRED history for {series}: ends {frame.index.max().date()}, "
            f"expected at least {MIN_FRED_END.date()}"
        )
    path = DATA_DIR / f"fred_{series}.csv"
    frame.to_csv(path, index_label="date")
    return {
        "id": series,
        "url": url,
        "description_url": f"https://fred.stlouisfed.org/series/{series}",
        "description": description,
        "rows": len(frame),
        "start": frame.index.min().date().isoformat(),
        "end": frame.index.max().date().isoformat(),
        "path": str(path.relative_to(ROOT)),
        "notes": "FRED observations are cached as published; historical revisions may remain.",
    }


def fetch_cape() -> dict:
    response = _get(SHILLER_TABLE_URL)
    tables = pd.read_html(io.StringIO(response.text))
    if not tables:
        raise RuntimeError("No CAPE table found")
    frame = tables[0].iloc[:, :2].copy()
    frame.columns = ["date", "CAPE"]
    frame["date"] = pd.to_datetime(frame["date"], format="mixed", errors="coerce")
    frame["date"] = frame["date"].dt.to_period("M").dt.to_timestamp("M")
    frame["CAPE"] = pd.to_numeric(
        frame["CAPE"].astype(str).str.extract(r"([-+]?\d+(?:\.\d+)?)")[0],
        errors="coerce",
    )
    frame = (
        frame.dropna()
        .drop_duplicates("date", keep="first")
        .set_index("date")
        .sort_index()
    )
    path = DATA_DIR / "shiller_cape_monthly.csv"
    frame.to_csv(path, index_label="date")
    return {
        "id": "shiller_cape_monthly",
        "url": SHILLER_TABLE_URL,
        "description_url": SHILLER_METHOD_URL,
        "rows": len(frame),
        "start": frame.index.min().date().isoformat(),
        "end": frame.index.max().date().isoformat(),
        "path": str(path.relative_to(ROOT)),
        "notes": (
            "Current monthly table is mirrored by multpl; methodology and long-run "
            "series provenance are Robert Shiller's Yale data."
        ),
    }


def main() -> int:
    retrieved_at = datetime.now(timezone.utc).isoformat()
    sources = [fetch_fama_french()]
    for series, description in FRED_SERIES.items():
        sources.append(fetch_fred(series, description))
    sources.append(fetch_cape())

    manifest = {
        "retrieved_at_utc": retrieved_at,
        "frequency": "monthly analysis; NFCI source is weekly and aggregated later",
        "sources": sources,
        "known_limitations": [
            "UNRATE and some FRED history can be revised; this is not an ALFRED vintage panel.",
            "BAA10YM is a long-history proxy for the research literature's excess bond premium.",
            "CAPE after Yale's latest complete workbook uses a public mirror.",
            "NBER recession dates are retrospective labels and are never used by the strategy.",
        ],
    }
    manifest_path = DATA_DIR / "source_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

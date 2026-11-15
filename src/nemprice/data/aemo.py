"""Download AEMO "aggregated price and demand" CSVs: one file per region per month.

What you learn here:
    - building URLs from a template
    - making HTTP GET requests with `requests` (headers, timeouts, status codes)
    - saving raw bytes to disk and skipping files you already have (caching)
    - reading many CSVs into one DataFrame

Rule: raw files are saved exactly as downloaded and never edited. Cleaning happens in clean.py.

Status: www.aemo.com.au blocks scripted requests (Cloudflare), so the real files in data/raw/aemo/
were produced by newweb.py (NEMWEB via NEMOSIS) in this same CSV layout. The download functions
here are kept as the tested HTTP exercise; download_all is optional and not used by the pipeline.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests


def month_range(start: str, end: str) -> list[tuple[int, int]]:
    """All (year, month) pairs from start to end inclusive.

    Example:
        >>> month_range("2021-11", "2022-02")
        [(2021, 11), (2021, 12), (2022, 1), (2022, 2)]

    Hints:
        - pd.period_range(start, end, freq="M") gives monthly periods; each has .year and .month
        - or write the loop yourself: increment month, roll over to January
    """
    return [(p.year, p.month) for p in pd.period_range(start, end, freq="M")]


def build_url(region: str, year: int, month: int, url_template: str) -> str:
    """Fill the URL template from config.

    Example:
        >>> build_url("NSW1", 2021, 10, "https://x/PRICE_AND_DEMAND_{yyyymm}_{region}.csv")
        'https://x/PRICE_AND_DEMAND_202110_NSW1.csv'

    Hints:
        - str.format(**kwargs) fills {placeholders}
        - month must be zero-padded: f"{month:02d}"
    """


    information = {"region": region, "yyyymm": f"{year}{month:02d}"}
    url = url_template.format(**information)
    return url


def raw_filename(region: str, year: int, month: int) -> str:
    """Local file name for one month, e.g. 'PRICE_AND_DEMAND_202110_NSW1.csv'."""
    return f"PRICE_AND_DEMAND_{year}{month:02d}_{region}.csv"


def download_month(
    region: str,
    year: int,
    month: int,
    out_dir: Path,
    url_template: str,
    user_agent: str,
    timeout: float = 30,
    overwrite: bool = False,
) -> Path:
    """Download one monthly CSV to out_dir and return its path.

    Behaviour:
        - if the file already exists and overwrite is False: do not download, just return the path
        - send a User-Agent header (many servers return 403 without one)
        - raise an error on a non-200 response instead of silently saving an HTML error page

    Hints:
        - requests.get(url, headers={"User-Agent": ...}, timeout=timeout)
        - response.raise_for_status()
        - Path.write_bytes(response.content)
        - sanity check: the first bytes of a real file should start with "REGION" (the CSV header)
    """
    
    path = Path(out_dir) / raw_filename(region, year, month)
    if path.exists() and not overwrite:
        return path
    
    url = build_url(region, year, month, url_template)
    response = requests.get(url, headers = {"User-Agent": user_agent}, timeout = timeout)
    response.raise_for_status()
    path.parent.mkdir(parents = True, exist_ok= True)
    path.write_bytes(response.content)
    return path


def download_all(
    regions: list[str],
    start_month: str,
    end_month: str,
    out_dir: Path,
    url_template: str,
    user_agent: str,
    timeout: float = 30,
    sleep_seconds: float = 1.0,
) -> list[Path]:
    """Loop over regions x months, calling download_month. Returns the list of saved paths.

    Hints:
        - time.sleep(sleep_seconds) between requests
        - print or log progress, e.g. "NSW1 2021-10 ok"
        - wrap each call in try/except so one failed month doesn't kill the loop;
          collect failures and print them at the end so you can retry
    """
    raise NotImplementedError


def load_raw(raw_dir: Path, regions: list[str] | None = None) -> pd.DataFrame:
    """Read every raw CSV in raw_dir into one DataFrame (columns exactly as AEMO provides them).

    Expected AEMO columns: REGION, SETTLEMENTDATE, TOTALDEMAND, RRP, PERIODTYPE

    Hints:
        - sorted(raw_dir.glob("PRICE_AND_DEMAND_*.csv"))
        - pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
        - filter to `regions` if given
    """
    raw_dir = Path(raw_dir)
    # glob find files that match the patterns
    paths = sorted(raw_dir.glob("PRICE_AND_DEMAND_*.csv"))
    if not paths:
        raise FileNotFoundError(f"No PRICE_AND_DEMAND_*.csv files in {raw_dir}")
    aemo = pd.concat([pd.read_csv(p) for p in paths], ignore_index = True)

    if regions is None:
        return aemo
    else:
        return aemo[aemo["REGION"].isin(regions)]


# The if __name__ == "__main__": block runs only when I execute the file directly.
# Importing the file never runs that block, but all its functions, including main(), can still be called by whoever imports it

if __name__ == "__main__":
    print(month_range("2021-11", "2022-02"))
    print(build_url("NSW1", 2021, 6, "https://x/PRICE_AND_DEMAND_{yyyymm}_{region}.csv"))
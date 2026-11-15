"""Download NEM price + demand from NEMWEB (via NEMOSIS) and save them in the SAME format as the
AEMO "aggregated price and demand" CSVs, so load_raw / parse_raw / the rest of the pipeline work
unchanged.

Why: www.aemo.com.au blocks scripts (Cloudflare). NEMWEB (nemweb.com.au) is AEMO's bulk-data
site meant for programmatic access. NEMOSIS is the standard package for reading it.

Sources (5-minute data):
    price   TRADINGPRICE.RRP                      (since 5-minute settlement, Oct 2021)
    demand  DISPATCHREGIONSUM.TOTALDEMAND         (INTERVENTION == 0 rows only)

Output, one file per region per month, e.g. data/raw/aemo/PRICE_AND_DEMAND_202201_SA1.csv with
columns REGION, SETTLEMENTDATE ("YYYY/MM/DD HH:MM:SS", interval END, AEST), TOTALDEMAND, RRP, PERIODTYPE

Setup:  pip install nemosis
Run (from the repo root), always try ONE month first:
    python src/nemprice/data/newweb.py --start 2022-01 --end 2022-01
    python src/nemprice/data/newweb.py
Existing files are skipped (so it resumes after a crash). --overwrite replaces them.
Raw NEMWEB zips are cached in data/raw/nemosis_cache/ (git-ignored); delete it to free disk space.
"""

from __future__ import annotations

import argparse
import calendar
import time
from pathlib import Path

import pandas as pd

from nemprice.config import get_path, load_config

INTERVALS_5MIN_PER_DAY = 288


def month_bounds(year: int, month: int) -> tuple[str, str]:
    """NEMOSIS keeps SETTLEMENTDATE in (start, end], which is exactly one month of interval ENDS:
    00:05 on the 1st ... 00:00 on the 1st of the next month (same as AEMO's monthly files)."""
    start = pd.Timestamp(year=year, month=month, day=1)
    end = start + pd.offsets.MonthBegin(1)
    fmt = "%Y/%m/%d %H:%M:%S"
    return start.strftime(fmt), end.strftime(fmt)


def fetch_month(year: int, month: int, cache_dir: Path) -> pd.DataFrame:
    """Download (or read from cache) one month for ALL regions; return AEMO-style columns."""
    from nemosis import dynamic_data_compiler  # imported here so --help works without nemosis

    start, end = month_bounds(year, month)
    prices = dynamic_data_compiler(
        start, end, "TRADINGPRICE", str(cache_dir),
        select_columns=["SETTLEMENTDATE", "REGIONID", "RRP"], keep_csv=False,
    )
    demand = dynamic_data_compiler(
        start, end, "DISPATCHREGIONSUM", str(cache_dir),
        select_columns=["SETTLEMENTDATE", "REGIONID", "TOTALDEMAND", "INTERVENTION"], keep_csv=False,
    )
    return to_aemo_format(prices, demand)


def to_aemo_format(prices: pd.DataFrame, demand: pd.DataFrame) -> pd.DataFrame:
    """Merge price and demand into the aggregated-CSV layout."""
    demand = demand[pd.to_numeric(demand["INTERVENTION"]) == 0]   # one row per interval: normal run
    demand = demand.drop_duplicates(["SETTLEMENTDATE", "REGIONID"])
    prices = prices.drop_duplicates(["SETTLEMENTDATE", "REGIONID"])

    df = prices.merge(demand[["SETTLEMENTDATE", "REGIONID", "TOTALDEMAND"]],
                      on=["SETTLEMENTDATE", "REGIONID"], how="left")
    df = df.rename(columns={"REGIONID": "REGION"})
    df["SETTLEMENTDATE"] = pd.to_datetime(df["SETTLEMENTDATE"])
    df["RRP"] = pd.to_numeric(df["RRP"])
    df["TOTALDEMAND"] = pd.to_numeric(df["TOTALDEMAND"])
    df["PERIODTYPE"] = "TRADE"
    df = df.sort_values(["REGION", "SETTLEMENTDATE"]).reset_index(drop=True)
    return df[["REGION", "SETTLEMENTDATE", "TOTALDEMAND", "RRP", "PERIODTYPE"]]


def write_region_files(df: pd.DataFrame, year: int, month: int, regions: list[str], out_dir: Path,
                       overwrite: bool) -> list[str]:
    """One CSV per region; returns short status messages."""
    expected = calendar.monthrange(year, month)[1] * INTERVALS_5MIN_PER_DAY
    msgs = []
    for region in regions:
        path = out_dir / f"PRICE_AND_DEMAND_{year}{month:02d}_{region}.csv"
        if path.exists() and not overwrite:
            msgs.append(f"{region}: exists, skipped")
            continue
        part = df[df["REGION"] == region].copy()
        if part.empty:
            msgs.append(f"{region}: NO DATA, not written")
            continue
        part["SETTLEMENTDATE"] = part["SETTLEMENTDATE"].dt.strftime("%Y/%m/%d %H:%M:%S")
        part.to_csv(path, index=False)
        flags = []
        if len(part) != expected:
            flags.append(f"rows {len(part)} != expected {expected}")
        n_missing_demand = int(part["TOTALDEMAND"].isna().sum())
        if n_missing_demand:
            flags.append(f"{n_missing_demand} rows without demand")
        msgs.append(f"{region}: {len(part)} rows" + (f"  WARNING: {'; '.join(flags)}" if flags else ""))
    return msgs


def main() -> None:
    cfg = load_config()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", default=cfg["data"]["start_month"], help="YYYY-MM")
    p.add_argument("--end", default=cfg["data"]["end_month"], help="YYYY-MM (inclusive)")
    p.add_argument("--regions", nargs="+", default=cfg["data"]["regions"])
    p.add_argument("--out-dir", default=None, help="default: paths.raw_aemo from config")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else get_path(cfg, "raw_aemo")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = get_path(cfg, "raw_aemo").parent / "nemosis_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    months = [(p_.year, p_.month) for p_ in pd.period_range(args.start, args.end, freq="M")]
    print(f"{len(months)} month(s) x {len(args.regions)} region(s) -> {out_dir}")

    failures = []
    for year, month in months:
        label = f"{year}-{month:02d}"
        targets = [out_dir / f"PRICE_AND_DEMAND_{year}{month:02d}_{r}.csv" for r in args.regions]
        if not args.overwrite and all(t.exists() for t in targets):
            print(f"{label}: all files exist, skipped")
            continue
        t0 = time.time()
        try:
            df = fetch_month(year, month, cache_dir)
        except Exception as e:  # noqa: BLE001  network / NEMWEB issues: record, keep going
            failures.append(label)
            print(f"{label}: FAILED ({type(e).__name__}: {e})")
            continue
        msgs = write_region_files(df, year, month, args.regions, out_dir, args.overwrite)
        print(f"{label} ({time.time() - t0:.0f}s): " + " | ".join(msgs))

    if failures:
        print("\nFailed months (re-run the same command to retry):", ", ".join(failures))
    else:
        print("\nDone.")


if __name__ == "__main__":
    main()
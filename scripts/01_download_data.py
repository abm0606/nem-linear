"""Step 1: download raw data.

AEMO prices: www.aemo.com.au blocks scripted requests (Cloudflare), so prices and demand come
             from AEMO's bulk-data site NEMWEB via NEMOSIS, written in the same CSV layout:
             python src/nemprice/data/newweb.py --start 2022-01 --end 2022-01   (one month first)
             python src/nemprice/data/newweb.py                                 (all months)
Weather:     python scripts/01_download_data.py --only weather
             python scripts/01_download_data.py --only weather --regions SA1   (try small first!)

Output: data/raw/weather/temperature.parquet
"""

import argparse

import pandas as pd

from nemprice.config import get_path, load_config
from nemprice.data.weather import fetch_all_regions


def main() -> None:
    cfg = load_config()
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=["aemo", "weather"], default=None)
    p.add_argument("--regions", nargs="+", default=cfg["data"]["regions"])
    p.add_argument("--start", default=cfg["data"]["start_month"])
    p.add_argument("--end", default=cfg["data"]["end_month"])
    args = p.parse_args()

    if args.only in (None, "aemo"):
        print("AEMO: run `python src/nemprice/data/newweb.py` (NEMWEB via NEMOSIS); "
              "www.aemo.com.au blocks scripted requests. Skipping.")

    if args.only in (None, "weather"):
        w = cfg["data"]["weather"]
        cities = {r: w["cities"][r] for r in args.regions}    # read cities from config

        # "2021-10" -> "2021-10-01";  "2026-09" -> "2026-10-01"
        # (one day past the end month: the last interval is labelled 00:00 on the next day)
        start_date = f"{args.start}-01"
        end_date = (pd.Period(args.end, freq="M") + 1).start_time.strftime("%Y-%m-%d")
        print(f"weather {start_date} -> {end_date} for {list(cities)}")

        df = fetch_all_regions(cities, w["archive_url"], start_date, end_date, w["timezone"])

        out = get_path(cfg, "raw_weather") / "temperature.parquet"
        df.to_parquet(out, index=False)
        print(f"saved {len(df):,} rows -> {out}")


if __name__ == "__main__":
    main()
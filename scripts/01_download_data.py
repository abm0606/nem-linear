"""Step 1: download raw data.

AEMO prices: www.aemo.com.au blocks scripted requests (Cloudflare), so prices and demand come
             from AEMO's bulk-data site NEMWEB via NEMOSIS, written in the same CSV layout:
             python src/nemprice/data/newweb.py --start 2022-01 --end 2022-01   (one month first)
             python src/nemprice/data/newweb.py                                 (all months)
Weather:     python scripts/01_download_data.py --only weather
             python scripts/01_download_data.py --only weather --regions SA1   (try small first!)
             --source forecast|archive overrides data.weather.source in config

Output: data/raw/weather/temperature_<source>.parquet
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
    p.add_argument("--source", choices=["forecast", "archive"],
                   default=cfg["data"]["weather"].get("source", "archive"))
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

        if args.source == "forecast":       # 24 h-ahead forecast: available day-ahead
            url, variable, model = w["forecast_url"], w["forecast_variable"], w["forecast_model"]
        else:                               # observed (reanalysis)
            url, variable, model = w["archive_url"], "temperature_2m", None
        print(f"source={args.source}: {variable} from {url}" + (f" (model {model})" if model else ""))

        df = fetch_all_regions(cities, url, start_date, end_date, w["timezone"],
                               variable=variable, model=model)

        # Long gaps in the forecast archive: fill with observed temperature rather than a straight
        # line. They are documented and lie in the training period (Dec 2023 - Jan 2024).
        raw = get_path(cfg, "raw_weather")
        n_gap = int(df["long_gap"].sum())
        if n_gap:
            archive_path = raw / "temperature_archive.parquet"
            if archive_path.exists():
                obs = pd.read_parquet(archive_path)[["region", "time", "temperature"]]
                df = df.merge(obs.rename(columns={"temperature": "observed"}),
                              on=["region", "time"], how="left", validate="one_to_one")
                use_obs = df["long_gap"] & df["observed"].notna()
                df.loc[use_obs, "temperature"] = df.loc[use_obs, "observed"]
                gap_times = df.loc[df["long_gap"], "time"]
                print(f"filled {int(use_obs.sum()):,} half-hourly values in long gaps with observed "
                      f"temperature ({gap_times.min()} -> {gap_times.max()})")
                df = df.drop(columns="observed")
            else:
                print(f"WARNING: {n_gap:,} values interpolated across long gaps "
                      f"(no {archive_path.name} to fill them from)")
        df = df.drop(columns="long_gap")

        out = raw / f"temperature_{args.source}.parquet"
        df.to_parquet(out, index=False)
        print(f"saved {len(df):,} rows -> {out}")


if __name__ == "__main__":
    main()
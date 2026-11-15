"""Step 2: raw AEMO CSVs -> clean 30-minute table.

Run:    python scripts/02_clean_data.py
Output: data/interim/prices_30min.parquet
Prints: the completeness report; READ IT before moving on.
"""


from nemprice.config import get_path, load_config
from nemprice.data.aemo import load_raw
from nemprice.data.clean import (
    add_date_interval,
    aggregate_to_30min,
    check_completeness,
    flag_regimes,
    parse_raw,
)


def main() -> None:
    cfg = load_config()
    raw_dir = get_path(cfg, "raw_aemo")
    interim = get_path(cfg, "interim")
    regime = cfg["data"]["regime"]

    parsed = parse_raw(load_raw(raw_dir, cfg["data"]["regions"]))   # all 5 regions

    df = aggregate_to_30min(parsed)
    print(check_completeness(df))
    df = add_date_interval(df)
    df = flag_regimes(df, regime["suspension_start"], regime["suspension_end"])

    out = interim / "prices_30min.parquet"
    df.to_parquet(out, index=False)
    print(f"saved {len(df):,} rows -> {out}")


if __name__ == "__main__":
    main()

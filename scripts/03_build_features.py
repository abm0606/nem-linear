import pandas as pd

from nemprice.config import get_path, load_config
from nemprice.data.split import assign_split
from nemprice.features.build import build_feature_table


def main() -> None:
    cfg = load_config()
    interim = get_path(cfg, "interim")
    processed = get_path(cfg, "processed")
    source = cfg["data"]["weather"].get("source", "archive")
    weather_path = get_path(cfg, "raw_weather") / f"temperature_{source}.parquet"
    if not weather_path.exists():
        raise SystemExit(f"{weather_path} not found. Run: "
                         f"python scripts/01_download_data.py --only weather --source {source}")
    print("weather:", weather_path.name)

    prices = pd.read_parquet(interim / "prices_30min.parquet")
    weather = pd.read_parquet(weather_path) if weather_path.exists() else None

    feats = build_feature_table(prices, weather, cfg)
    feats["split"] = assign_split(feats["date"], cfg["split"])

    print("shape:", feats.shape)
    print("share of NaN per column (non-zero only):")
    print(feats.isna().mean()[lambda s: s > 0].sort_values(ascending=False).round(4))
    print("rows per split:")
    print(feats["split"].value_counts(dropna=False))

    out = processed / "features.parquet"
    feats.to_parquet(out, index=False)
    print("saved:", out)


if __name__ == "__main__":
    main()
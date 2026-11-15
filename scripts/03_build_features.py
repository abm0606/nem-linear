"""Step 3: clean table (+ weather) -> feature table.

Run:    python scripts/03_build_features.py
Output: data/processed/features.parquet

Team note: in the group project, member D publishes the frozen shared feature table. When it
exists, point your backtest at that file instead of this one, and keep this pipeline as your own
practice and cross-check (do your numbers match theirs?).
"""

from nemprice.config import get_path, load_config


def main() -> None:
    cfg = load_config()
    interim = get_path(cfg, "interim")
    processed = get_path(cfg, "processed")
    weather_path = get_path(cfg, "raw_weather") / "temperature.parquet"

    # TODO 1: prices = pd.read_parquet(interim / "prices_30min.parquet")
    # TODO 2: weather = pd.read_parquet(weather_path) if it exists, else None
    # TODO 3: feats = build_feature_table(prices, weather, cfg)
    # TODO 4: add the split label: feats["split"] = assign_split(feats["date"], cfg["split"])
    # TODO 5: print shape, share of NaN per column, rows per split; save to processed/features.parquet
    _ = (interim, processed, weather_path)
    raise NotImplementedError


if __name__ == "__main__":
    main()

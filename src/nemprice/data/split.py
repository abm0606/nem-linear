"""Chronological train / validation / test split (brief, Section 2.3).

The split is by the TARGET day (`date` column). Never shuffle. Never touch "test" until the
team freezes results; the code makes you ask for it explicitly.
"""

from __future__ import annotations

import pandas as pd


def assign_split(dates: pd.Series, split_cfg: dict) -> pd.Series:
    """Label each date "train", "val" or "test"; dates outside every range get NaN.

    split_cfg (from config): {"train": ["2021-10-01", "2024-09-30"], "val": [...], "test": [...]}
    Bounds are inclusive.

    Hints:
        - start with pd.Series(pd.NA or None, index=dates.index, dtype="object")
        - for name, (lo, hi) in split_cfg.items(): mask = dates.between(lo, hi)
        - check the ranges don't overlap: assert no date gets two labels
    """
    dates = pd.to_datetime(dates)
    s = pd.Series(index = dates.index, dtype = "string")
    for name, (lo, hi) in split_cfg.items():
        mask = dates.between(lo, hi)
        assert s[mask].isna().all(), f"split '{name}' overlaps another split"
        s[mask] = name

    return s


def get_split(df: pd.DataFrame, name: str, split_cfg: dict, allow_test: bool = False) -> pd.DataFrame:
    """Rows of df whose `date` falls in split `name`.

    Raises ValueError if name == "test" and allow_test is False (the guard against peeking).
    """
    if name == "test" and allow_test is False:
        raise ValueError("Peeking is not allowed")

    # pandas aligns on index labels, never on position
    labels = assign_split(df["date"], split_cfg)
    return df.assign(split=labels).query("split == @name").drop(columns="split")

if __name__ == "__main__":
    from nemprice.config import get_path, load_config

    cfg = load_config()
    df = pd.read_parquet(get_path(cfg, "interim") / "prices_30min.parquet")

    for name in ["train", "val"]:
        part = get_split(df, name, cfg["split"])
        print(f"{name:5s} {len(part):>7,} rows  {part['date'].min():%Y-%m-%d} -> {part['date'].max():%Y-%m-%d}")

    try:
        get_split(df, "test", cfg["split"])
    except ValueError as e:
        print("test  blocked:", e)

    test = get_split(df, "test", cfg["split"], allow_test=True)
    print(f"test  {len(test):>7,} rows  (allow_test=True)")
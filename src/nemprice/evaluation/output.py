"""Write forecasts in the team's output schema (brief, Section 7).

One CSV per model run, columns exactly nemprice.schema.OUTPUT_COLUMNS, prices in AUD/MWh.
Unsupported columns are left blank (NaN -> empty cell in CSV). The central scoring script reads
these files, so a wrong column name or order breaks everyone's comparison.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from nemprice.schema import OUTPUT_COLUMNS, QUANTILE_COLUMNS

def to_output_frame(df: pd.DataFrame, model_name: str) -> pd.DataFrame:
    """Convert backtest results (already back-transformed to AUD/MWh) to the output schema.

    Input df must have: region, date, interval, rrp (the realised price)
    and may have any of: y_hat, q05, q25, q50, q75, q95, p_spike

    Output:
        - columns exactly OUTPUT_COLUMNS, in that order
        - y_true = rrp; model = model_name; missing optional columns filled with NaN
        - date as a "YYYY-MM-DD" string; interval as int
        - raise ValueError if any interval is outside 1..48, or if (region, date, interval) repeats

    Hints:
        - out = pd.DataFrame(index=df.index); fill column by column; out = out[OUTPUT_COLUMNS]
        - df["date"].dt.strftime("%Y-%m-%d")
    """
    required = ["region", "date", "interval", "rrp"]
    if not all(item in df.columns for item in required):
        raise ValueError("Missing some columns")

    out = df.reindex(columns = OUTPUT_COLUMNS).copy()
    
    out["y_true"] = df["rrp"]
    out["model"] = model_name
    out["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")

    intervals = pd.to_numeric(df["interval"], errors="coerce")
    if not intervals.isin(range(1, 49)).all():
        raise ValueError("Invalid intervals")

    out["interval"] = intervals.astype(int)

    if out.duplicated(subset=["region", "date", "interval"]).any():
        raise ValueError(
            "Duplicated combination of region, date, and interval"
        )

    return out
    

    raise NotImplementedError


def write_output(out: pd.DataFrame, out_dir: Path, run_name: str) -> Path:
    """Save to out_dir / f"{run_name}.csv" (index=False) and return the path.

    Suggested run_name: f"{model}_{split}_{YYYYmmdd-HHMM}", so runs never overwrite each other.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    path = out_dir/ f"{run_name}.csv"
    out.to_csv(path, index = False)

    return path
    raise NotImplementedError

"""Step 5: export the two files Ray needs for the Multiple Testing & Diebold-Mariano section.

Run AFTER the test-split backtests exist:
    python scripts/04_run_backtest.py --model arx   --split test --allow-test
    python scripts/04_run_backtest.py --model lear  --split test --allow-test
    (optional) python scripts/04_run_backtest.py --model naive --split test --allow-test

Then:
    python scripts/05_export_for_ray.py --part preds     # -> outputs/for_ray/preds_ARX.csv, preds_LASSO.csv
    python scripts/05_export_for_ray.py --part pvalues   # -> outputs/for_ray/driver_pvalues.csv
    python scripts/05_export_for_ray.py                  # both

Files 1 (preds_<MODEL>.csv, one per model)
    region, date, interval, y_true, <MODEL>
    87,600 rows, sorted by [region, date, interval], all on the np.arcsinh(rrp) scale, no NaNs.
    Our LEAR is ARX estimated with a LASSO penalty, so it is Ray's "LASSO" model.
    Seasonal_Naive is written only if a naive test run exists.

File 2 (driver_pvalues.csv)
    outcome, region, driver, estimate, p_raw
    One INFERENTIAL logit per (outcome, region), fitted on all pre-test data
    (train + val, 2021-10-01 .. 2025-09-30). The test split is never used here.
        outcome "spike":    1{rrp > spike_threshold (300)}
        outcome "negative": 1{rrp < 0}
    - estimate: MLE coefficient (log-odds per unit of the driver), unpenalised, unweighted
    - p_raw:   two-sided Wald p-value with standard errors clustered by trading day.
               The 48 half-hours of one day are strongly dependent (spikes come in runs), so
               i.i.d. standard errors would be far too small and almost every p-value ~ 0.
    The coefficients come from statsmodels and are cross-checked against your own
    fit_logistic_newton (models/logistic.py).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from nemprice.config import get_path, load_config
from nemprice.models.logistic import fit_logistic_newton

# ---------------------------------------------------------------- File 1 settings
# Ray's column name -> our model name in outputs/forecasts/{model}_test_*.csv
PRED_MODELS = {"ARX": "arx", "LASSO": "lear", "Seasonal_Naive": "naive"}
OPTIONAL_MODELS = {"Seasonal_Naive"}
KEYS = ["region", "date", "interval"]
N_DAYS, N_INTERVALS = 365, 48

# ---------------------------------------------------------------- File 2 settings
# Same driver names for every region and both outcomes (Ray needs identical names across regions).
# Edit this list if the team agrees on different drivers; everything else adapts.
DRIVERS = [
    "demand_gw",     # realised regional demand of the interval, GW
    "temperature",   # realised temperature of the interval, deg C
    "y_lag1d",       # asinh price of the same half-hour yesterday (persistence)
    "midday",        # 1 if the interval ends 10:30-16:00 (intervals 21-32): rooftop-solar hours
    "evening_peak",  # 1 if the interval ends 17:30-21:00 (intervals 35-42)
    "non_working_day",
]


# ================================================================ File 1
def latest_run(forecast_dir: Path, model: str, optional: bool = False) -> Path | None:
    files = sorted(forecast_dir.glob(f"{model}_test_*.csv"))   # timestamp in the name sorts by time
    if not files and optional:
        return None
    if not files:
        raise SystemExit(
            f"No {model}_test_*.csv in {forecast_dir}. Run first:\n"
            f"  python scripts/04_run_backtest.py --model {model} --split test --allow-test"
        )
    return files[-1]


def build_predictions(cfg: dict) -> pd.DataFrame:
    scale = cfg["targets"]["asinh_scale"]
    if scale != 1.0:
        print(f"note: asinh_scale = {scale}; Ray's scale is np.arcsinh(rrp), so we use that, not y.")

    forecast_dir = get_path(cfg, "forecasts")
    merged = None
    used = {}
    for col, model in PRED_MODELS.items():
        path = latest_run(forecast_dir, model, optional=col in OPTIONAL_MODELS)
        if path is None:
            print(f"{col:15s} -- no test run, skipped")
            continue
        used[col] = model
        print(f"{col:15s} <- {path.name}")
        df = pd.read_csv(path, usecols=KEYS + ["y_true", "y_hat"])
        df = df.rename(columns={"y_hat": col, "y_true": f"y_true_{model}"})
        merged = df if merged is None else merged.merge(df, on=KEYS, how="outer", validate="one_to_one")

    # every run must have seen the same realised prices
    y_cols = [f"y_true_{m}" for m in used.values()]
    spread = merged[y_cols].max(axis=1) - merged[y_cols].min(axis=1)
    if (spread > 1e-6).any():
        raise SystemExit(f"y_true differs between model files on {(spread > 1e-6).sum()} rows")
    merged["y_true"] = merged[y_cols[0]]

    # AUD/MWh -> Ray's scale. The CSVs hold y_hat = scale * sinh(pred), so with scale 1 this
    # recovers the model's own asinh-scale prediction exactly (up to float rounding).
    out = merged[KEYS].copy()
    out["y_true"] = np.arcsinh(merged["y_true"])
    for col in used:
        out[col] = np.arcsinh(merged[col])
    out["interval"] = out["interval"].astype(int)
    return out.sort_values(KEYS).reset_index(drop=True)


def check_predictions(out: pd.DataFrame, cfg: dict) -> None:
    regions = cfg["data"]["regions"]
    problems = []
    n_expected = N_DAYS * N_INTERVALS * len(regions)
    if len(out) != n_expected:
        problems.append(f"{len(out):,} rows, expected {n_expected:,}")
    per_region = out.groupby("region").size()
    bad = per_region[per_region != N_DAYS * N_INTERVALS]
    if len(bad) or set(per_region.index) != set(regions):
        problems.append(f"rows per region:\n{per_region.to_string()}")
    lo, hi = cfg["split"]["test"]
    if out["date"].min() != lo or out["date"].max() != hi or out["date"].nunique() != N_DAYS:
        problems.append(f"dates {out['date'].min()} .. {out['date'].max()}, "
                        f"{out['date'].nunique()} unique (expected {lo} .. {hi}, {N_DAYS})")
    if not out["interval"].between(1, N_INTERVALS).all():
        problems.append("interval outside 1..48")
    if out.duplicated(KEYS).any():
        problems.append(f"{out.duplicated(KEYS).sum()} duplicated (region, date, interval)")
    nan = out.isna().sum()
    if nan.any():
        problems.append("NaNs per column:\n" + nan[nan > 0].to_string()
                        + "\nfirst NaN rows:\n" + out[out.isna().any(axis=1)].head(10).to_string())
    if problems:
        raise SystemExit("prediction files NOT written:\n- " + "\n- ".join(problems))


# ================================================================ File 2
def inference_sample(cfg: dict, keep_suspension: bool) -> pd.DataFrame:
    feats = pd.read_parquet(get_path(cfg, "processed") / "features.parquet")
    train_start = cfg["split"]["train"][0]
    val_end = cfg["split"]["val"][1]
    df = feats[feats["date"].between(train_start, val_end)].copy()   # never the test split

    df["demand_gw"] = df["demand"] / 1000.0
    df["midday"] = df["interval"].between(21, 32).astype(int)
    df["evening_peak"] = df["interval"].between(35, 42).astype(int)
    df["non_working_day"] = ((df["is_weekend"] == 1) | (df["is_holiday"] == 1)).astype(int)
    df["spike"] = (df["rrp"] > cfg["targets"]["spike_threshold"]).astype(int)
    df["negative"] = (df["rrp"] < 0).astype(int)

    if not keep_suspension:
        # June 2022 administered pricing: the cap was exactly the 300 threshold, so these labels
        # come from a regulatory formula, not from supply and demand. Rows stay in the dataset;
        # they are only left out of THIS fit (see docs/decisions.md).
        df = df[df["suspension"] == 0]

    missing = [c for c in DRIVERS + ["rrp", "region", "date"] if c not in df.columns]
    if missing:
        raise SystemExit(f"features.parquet lacks columns {missing}")
    return df.dropna(subset=DRIVERS + ["rrp"])


def fit_region(g: pd.DataFrame, region: str, outcome: str) -> pd.DataFrame:
    X = sm.add_constant(g[DRIVERS].astype(float), has_constant="add")
    y = g[outcome].astype(float)
    region = f"{outcome}/{region}"     # for messages only

    for d in DRIVERS:
        if g[d].nunique() < 2:
            raise SystemExit(f"{region}: driver {d!r} is constant in the sample, cannot be estimated")

    res = sm.Logit(y, X).fit(
        disp=0, maxiter=200,
        cov_type="cluster", cov_kwds={"groups": pd.factorize(g["date"])[0]},
    )
    if not res.mle_retvals["converged"]:
        raise SystemExit(f"{region}: logit did not converge (quasi-separation?)")

    # cross-check: your Newton-Raphson must give the same MLE
    beta_own = fit_logistic_newton(X.to_numpy(), y.to_numpy())
    if not np.allclose(beta_own, res.params.to_numpy(), rtol=1e-5, atol=1e-6):
        raise SystemExit(f"{region}: fit_logistic_newton disagrees with statsmodels:\n"
                         f"{np.c_[beta_own, res.params.to_numpy()]}")

    se = res.bse[DRIVERS]
    if (se > 1e3).any() or not np.isfinite(res.pvalues[DRIVERS]).all():
        raise SystemExit(f"{region}: unstable estimates (huge SE / non-finite p), "
                         f"likely separation:\n{res.summary2().tables[1]}")

    print(f"{region}: n = {len(g):,}, events = {int(y.sum()):,} ({y.mean():.2%}), "
          f"days = {g['date'].nunique():,}")
    return pd.DataFrame({
        "outcome": outcome,
        "region": region.split("/")[1],
        "driver": DRIVERS,
        "estimate": res.params[DRIVERS].to_numpy(),
        "p_raw": res.pvalues[DRIVERS].to_numpy(),
    })


def build_driver_pvalues(cfg: dict, keep_suspension: bool) -> pd.DataFrame:
    df = inference_sample(cfg, keep_suspension)
    thr = cfg["targets"]["spike_threshold"]
    print(f"spike = 1{{rrp > {thr:g}}}, negative = 1{{rrp < 0}}; "
          f"sample {df['date'].min():%Y-%m-%d} .. {df['date'].max():%Y-%m-%d}; "
          f"June 2022 suspension rows {'kept' if keep_suspension else 'excluded'}")
    out = pd.concat([fit_region(df[df["region"] == r], r, outcome)
                     for outcome in ["spike", "negative"] for r in cfg["data"]["regions"]],
                    ignore_index=True)
    if out.isna().any().any():
        raise SystemExit("NaNs in driver_pvalues, not written")
    return out


# ================================================================ main
def main() -> None:
    cfg = load_config()
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=["preds", "pvalues", "all"], default="all")
    p.add_argument("--keep-suspension", action="store_true",
                   help="include 12-24 Jun 2022 in the driver logits (default: excluded)")
    args = p.parse_args()

    out_dir = get_path(cfg, "forecasts").parent / "for_ray"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.part in ("preds", "all"):
        preds = build_predictions(cfg)
        check_predictions(preds, cfg)
        models = [c for c in PRED_MODELS if c in preds.columns]
        for col in models:          # Ray's format: one file per model
            path = out_dir / f"preds_{col}.csv"
            preds[KEYS + ["y_true", col]].to_csv(path, index=False)
            print(f"saved {path}  ({len(preds):,} rows)")
        sq = preds[models].sub(preds["y_true"], axis=0).pow(2)
        print("MSE on the arcsinh scale, by region:")
        print(sq.groupby(preds["region"]).mean().round(4).to_string())

    if args.part in ("pvalues", "all"):
        pv = build_driver_pvalues(cfg, args.keep_suspension)
        path = out_dir / "driver_pvalues.csv"
        pv.to_csv(path, index=False)
        print(f"saved {path}  ({len(pv)} rows)")
        for outcome, g in pv.groupby("outcome", sort=False):
            print(f"\np_raw, outcome = {outcome}:")
            print(g.pivot(index="driver", columns="region", values="p_raw")
                   .reindex(DRIVERS).map(lambda v: f"{v:.3g}").to_string())


if __name__ == "__main__":
    main()

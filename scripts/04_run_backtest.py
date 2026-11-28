"""Step 4: rolling-origin backtest for one model, all regions -> output-schema CSV + score table.

Run:  python scripts/04_run_backtest.py --model naive --split val      (start here: it must run first)
      python scripts/04_run_backtest.py --model arx   --split val
      python scripts/04_run_backtest.py --model lear  --split val
      python scripts/04_run_backtest.py --model qarx  --split val
      python scripts/04_run_backtest.py --model logistic --split val
      --split test is refused unless you pass --allow-test (only after the team freezes results)

Output: outputs/forecasts/{model}_{split}_{timestamp}.csv
"""

import argparse
from datetime import datetime

import pandas as pd

from nemprice.config import get_path, load_config
from nemprice.evaluation.backtest import rolling_origin
from nemprice.evaluation.metrics import mae, score_table
from nemprice.evaluation.output import to_output_frame, write_output
from nemprice.features.build import arx_feature_columns, lear_feature_columns
from nemprice.features.transforms import inverse_asinh
from nemprice.models.arx import ARX
from nemprice.models.lear import LEAR
from nemprice.models.naive import SeasonalNaive
from nemprice.models.logistic import SpikeLogit
from nemprice.models.quantile import QuantileARX
from nemprice.schema import QUANTILE_COLUMNS
from nemprice.features.build import (add_prev_day_blocks, arx_feature_columns,
                                     lear_feature_columns, lear_variant_columns)

MODELS = ["naive", "arx", "lear", "lear1d", "lear_odd", "lear_block4", "qarx", "logistic"]

def make_factory(name: str, cfg: dict):
    """Return (model_factory, predict_method, output_names) for one model name."""
    if name == "naive":
        return (lambda: SeasonalNaive()), "predict", ("pred",)
    if name == "arx":
        cols = arx_feature_columns(cfg)
        return (lambda: ARX(cols)), "predict", ("pred",)
    if name == "lear":
        cols = lear_feature_columns(cfg)
        cv = cfg["model"]["lear_cv_splits"]
        return (lambda: LEAR(cols, cv_splits=cv)), "predict", ("pred",)
    
    if name == "lear1d":
        drop = {"y_lag2d", "y_lag3d", "y_lag7d", "demand_lag7d"}
        cols = [c for c in lear_feature_columns(cfg) if c not in drop]
        cv = cfg["model"]["lear_cv_splits"]
        return (lambda: LEAR(cols, cv_splits=cv)), "predict", ("pred",)
    if name in ("lear_odd", "lear_block4"):
        cols = lear_variant_columns(cfg, prev=name.removeprefix("lear_"))   # "odd" / "block4"
        cv = cfg["model"]["lear_cv_splits"]
        return (lambda: LEAR(cols, cv_splits=cv)), "predict", ("pred",)
    if name == "qarx":
        cols = arx_feature_columns(cfg)
        qs = cfg["model"]["quantiles"]          # [0.05, 0.25, 0.5, 0.75, 0.95] -> q05..q95
        return (lambda: QuantileARX(cols, qs)), "predict_quantiles", tuple(QUANTILE_COLUMNS)
    if name == "logistic":          # predictive spike model: P(rrp > 300) per half-hour
        cols = arx_feature_columns(cfg)
        return (lambda: SpikeLogit(cols, C=1.0, class_weight=None)), "predict_proba", ("p_spike",)
    raise NotImplementedError(f"model {name!r} not wired up yet")


def main() -> None:
    cfg = load_config()
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--allow-test", action="store_true")
    p.add_argument("--regions", nargs="+", default=cfg["data"]["regions"])
    p.add_argument("--refit-every", type=int, default=cfg["model"]["refit_every_days"],
                   help="override refit_every_days from config (e.g. 28 for a quick qarx run)")
    p.add_argument("--no-temperature", action="store_true",
                   help="drop temperature for this run only (config unchanged); output named <model>-noweather_...")
    args = p.parse_args()
    if args.no_temperature:
        cfg["features"]["use_temperature"] = False      # in-memory only: other runs are unaffected

    if args.split == "test" and not args.allow_test:
        raise SystemExit("Refusing to touch the test split. Pass --allow-test once results are frozen.")

    feats_path = get_path(cfg, "processed") / "features.parquet"
    out_dir = get_path(cfg, "forecasts")

    # 1) load features; the forecast window is the chosen split
    feats = pd.read_parquet(feats_path)
    if args.model == "lear_block4":
        feats = add_prev_day_blocks(feats, width=4)
    start, end = cfg["split"][args.split]
    scale = cfg["targets"]["asinh_scale"]

    # 2) model factory
    factory, method, names = make_factory(args.model, cfg)
    
    # 3) backtest each region separately (one set of models per region)
    results = []
    for region in args.regions:
        region_df = feats[feats["region"] == region].sort_values("settlement_time")
        res = rolling_origin(
            region_df, factory, start, end,
            refit_every=args.refit_every,
            train_window_days=cfg["model"]["train_window_days"],
            predict_method=method, output_names=names,
        )
        print(f"{region}: {len(res)} forecast rows", flush=True)
        results.append(res)
    results = pd.concat(results, ignore_index=True)

    # 4) back to AUD/MWh: models predict y = asinh(price / scale)
    if args.model == "qarx":
        for q in QUANTILE_COLUMNS:           # exact: asinh is monotone, so quantiles map to quantiles
            results[q] = inverse_asinh(results[q], scale)
        results["y_hat"] = results["q50"]    # median as the point forecast
    elif args.model != "logistic":       # logistic outputs a probability, not a price
        results["y_hat"] = inverse_asinh(results["pred"], scale)

    # 5) save in the team's output schema
    out = to_output_frame(results, args.model)
    tag = "-noweather" if args.no_temperature else ""
    run_name = f"{args.model}{tag}_{args.split}_{datetime.now():%Y%m%d-%H%M}"
    path = write_output(out, out_dir, run_name)
    print("saved:", path)

    # 6) scores, plus rMAE against the seasonal naive on the same rows
    print(score_table(out).round(3).to_string(index=False))
    if args.model not in ("naive", "logistic"):
        naive = inverse_asinh(results["y_lag7d"], scale)
        print("\nrMAE vs naive (MAE_model / MAE_naive):")
        for region, g in results.assign(naive=naive).groupby("region"):
            r = mae(g["rrp"], g["y_hat"]) / mae(g["rrp"], g["naive"])
            print(f"  {region}: {r:.3f}")


if __name__ == "__main__":
    main()

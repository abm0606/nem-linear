"""Step 4: rolling-origin backtest for one model, all regions -> output-schema CSV + score table.

Run:  python scripts/04_run_backtest.py --model naive --split val      (start here: it must run first)
      python scripts/04_run_backtest.py --model arx   --split val
      python scripts/04_run_backtest.py --model lear  --split val
      python scripts/04_run_backtest.py --model qarx  --split val
      python scripts/04_run_backtest.py --model logit --split val
      --split test is refused unless you pass --allow-test (only after the team freezes results)

Output: outputs/forecasts/{model}_{split}_{timestamp}.csv
"""

import argparse

from nemprice.config import get_path, load_config

MODELS = ["naive", "arx", "lear", "qarx", "logit"]


def main() -> None:
    cfg = load_config()
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--allow-test", action="store_true")
    p.add_argument("--regions", nargs="+", default=cfg["data"]["regions"])
    args = p.parse_args()

    if args.split == "test" and not args.allow_test:
        raise SystemExit("Refusing to touch the test split. Pass --allow-test once results are frozen.")

    feats_path = get_path(cfg, "processed") / "features.parquet"
    out_dir = get_path(cfg, "forecasts")

    # TODO 1: load features; forecast window = cfg["split"][args.split]
    # TODO 2: build a model_factory for args.model, e.g.
    #           cols = arx_feature_columns(cfg)
    #           factory = lambda: ARX(cols)
    #         (for logit use predict_method="predict_proba"; for qarx "predict_quantiles"
    #          with output_names=("z05", "z25", "z50", "z75", "z95"))
    # TODO 3: for each region: rolling_origin(region_df, factory, start, end,
    #                                          refit_every=cfg["model"]["refit_every_days"], ...)
    # TODO 4: back-transform predictions with inverse_asinh -> y_hat / q05..q95 (AUD/MWh)
    # TODO 5: out = to_output_frame(results, args.model); write_output(out, out_dir, run_name)
    # TODO 6: print(score_table(out)) and the rMAE vs the naive run
    _ = (feats_path, out_dir)
    raise NotImplementedError


if __name__ == "__main__":
    main()

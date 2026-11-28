# nem-linear: linear models for NEM electricity prices

Day-ahead forecasting of half-hourly electricity prices in Australia's National Electricity Market
(NSW, QLD, VIC, SA, TAS) with interpretable linear models:

- **ARX**: autoregressive model with exogenous inputs (price and demand lags, temperature,
  calendar), one regression per half-hour, estimated with a from-scratch OLS
- **LEAR**: LASSO-estimated ARX with time-series cross-validation
- **Quantile ARX**: quantile regression for 90% prediction intervals
- **Spike model**: logistic regression (Newton-Raphson MLE) for P(price > 300 AUD/MWh)

The repo includes the full data pipeline: NEMWEB price and demand download, 5-min to 30-min
aggregation, weather features, chronological train/validation/test splits and a rolling-origin
backtest with no look-ahead.

## Results (validation year, Oct 2024 to Sep 2025)

Relative MAE against a seasonal-naive forecast (same half-hour one week earlier); lower is better.

| Region | ARX | LEAR | Quantile ARX (median) |
|--------|-----|------|-----------------------|
| NSW1 | 0.625 | **0.584** | 0.611 |
| QLD1 | 0.647 | 0.634 | **0.632** |
| SA1  | 0.692 | 0.647 | **0.621** |
| TAS1 | 0.794 | 0.718 | **0.673** |
| VIC1 | 0.733 | 0.672 | **0.649** |

Quantile ARX 90% interval coverage: 0.86 to 0.92 across regions.
Spike model PR-AUC: 0.14 to 0.25 (spikes are about 1% of intervals).

## Layout

```
nem-linear/
├── config/config.yaml        all settings: regions, dates, split, URLs, lags, model options
├── data/                     (git-ignored) raw -> interim -> processed
├── docs/
│   ├── algo.md               objectives and estimation for each model
│   ├── decisions.md          log of modelling choices
│   └── data_dictionary.md    every column of the feature table
├── notebooks/                exploration only; reusable code goes into src/
├── outputs/
│   ├── forecasts/            one CSV per model run, shared output schema
│   └── figures/
├── scripts/                  thin entry points, run in order 01 -> 05
├── src/nemprice/
│   ├── config.py   schema.py           config loader, output schema
│   ├── data/       aemo.py weather.py  AEMO website client (unused), Open-Meteo weather
│   │               newweb.py           price/demand download: NEMWEB via NEMOSIS
│   │               clean.py split.py   5-min -> 30-min, timestamps, regimes, split
│   ├── features/   transforms.py       asinh
│   │               build.py            targets, calendar, lags, previous-day profile, weather
│   ├── models/     naive.py            seasonal-naive baseline
│   │               ols.py              OLS from scratch (numpy)
│   │               arx.py lear.py quantile.py logistic.py
│   └── evaluation/ metrics.py backtest.py output.py
└── tests/                    offline unit tests (pytest)
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                               # offline test suite
```

## Data

- **Prices and demand:** www.aemo.com.au blocks scripted requests (Cloudflare), so the AEMO
  "aggregated price and demand" CSVs can't be downloaded from the website by script. The same
  5-minute data (`TRADINGPRICE.RRP`, `DISPATCHREGIONSUM.TOTALDEMAND`) is pulled from NEMWEB,
  AEMO's bulk-data site, via [NEMOSIS](https://github.com/UNSW-CEEM/NEMOSIS), and saved in the
  original AEMO CSV layout (`src/nemprice/data/newweb.py`). `data/aemo.py` keeps the
  website-download code, but the pipeline doesn't use it.
- **Weather:** 24-hour-ahead temperature forecasts (NCEP GFS) from the Open-Meteo API.

Data files are git-ignored. Rerun the download steps to rebuild them.

## Running the pipeline

```bash
python src/nemprice/data/newweb.py --start 2022-01 --end 2022-01   # prices: try one month first
python src/nemprice/data/newweb.py                                  # prices: all months
python scripts/01_download_data.py --only weather                   # weather
python scripts/02_clean_data.py
python scripts/03_build_features.py
python scripts/04_run_backtest.py --model lear --split val
```

Models: `naive`, `arx`, `lear`, `lear1d`, `lear_odd`, `lear_block4`, `qarx`, `logistic`.
Each run writes `outputs/forecasts/{model}_{split}_{timestamp}.csv`.

## Evaluation rules

- **Information set:** forecasting day D+1 uses only data known at the end of day D. All lags ≥ 1 day.
  Demand only as a lag. Temperature is the 24-hour-ahead GFS forecast (via Open-Meteo), so it is
  available at forecast time.
- **No random k-fold.** Rolling origin only. Never shuffle time series.
- **Test year (Oct 2025 – Sep 2026)** is held out and only run with `--allow-test`.
- **Model on asinh scale; score on AUD/MWh.** Report MAE/RMSE relative to seasonal naive.
- **Spikes (> 300 AUD/MWh, ~1%):** Brier score and PR-AUC, never accuracy.
- **Regime breaks:** the June 2022 market suspension is handled in `config.yaml: regime.handling`;
  see `docs/decisions.md`.

## Useful commands

```bash
pytest                         # all offline tests
pytest tests/test_clean.py -v  # one file, verbose
pytest -x                      # stop at first failure
pytest -m network              # the real-API smoke test (needs internet)
ruff check src tests scripts   # lint
```

## References

- Lago, Marcjasz, De Schutter & Weron (2021), *Forecasting day-ahead electricity prices: A review of
  state-of-the-art algorithms, best practices and an open-access benchmark*, Applied Energy. (LEAR)
- Uniejewski, Weron & Ziel (2018), *Variance stabilizing transformations for electricity spot price
  forecasting*, IEEE Trans. Power Systems. (asinh)
- Diebold & Mariano (1995), *Comparing predictive accuracy*, JBES.

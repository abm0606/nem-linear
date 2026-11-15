# nem-linear: linear models for NEM electricity prices

Method 1 of the *Electricity Prices: Forecasting, Spikes and Regional Behaviour* group project:
**ARX, LEAR, quantile regression and logistic regression** for day-ahead half-hourly prices in
Australia's National Electricity Market, with my own data pipeline (API calls, cleaning, features).

This is a **learning skeleton**. Every function has a signature, a docstring that says exactly
what it must do, and hints, but no implementation. The tests in `tests/` are the specification:
implement a module, run its tests, and repeat until they pass.

```
nem-linear/
├── config/config.yaml        all settings: regions, dates, split, URLs, lags, model options
├── data/                     (git-ignored) raw -> interim -> processed
├── docs/
│   ├── decisions.md          log every modelling choice (the brief requires it)
│   └── data_dictionary.md    every column of the feature table
├── notebooks/                exploration only; reusable code goes into src/
├── outputs/
│   ├── forecasts/            one CSV per model run, team output schema
│   └── figures/
├── scripts/                  thin entry points, run in order 01 -> 04
├── src/nemprice/
│   ├── config.py   schema.py           provided: config loader, fixed team contracts
│   ├── data/       aemo.py weather.py  API calls (aemo.py = HTTP exercise)
│   │               newweb.py           real price/demand download: NEMWEB via NEMOSIS
│   │               clean.py split.py   5-min -> 30-min, timestamps, regimes, split
│   ├── features/   transforms.py       asinh
│   │               build.py            targets, calendar, lags, previous-day profile, weather
│   ├── models/     naive.py            provided: the reference example of the model interface
│   │               ols.py              OLS from scratch (numpy)
│   │               arx.py lear.py quantile.py logistic.py
│   └── evaluation/ metrics.py backtest.py output.py
└── tests/                    the spec: run offline in seconds
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"              # installs nemprice in editable mode + pytest
git init && git add . && git commit -m "skeleton"
pytest                               # expect ~74 failures: that's your to-do list
```

`pip install -e .` makes `import nemprice` work from anywhere (scripts, notebooks, tests), and
edits to `src/` take effect without reinstalling.

## Roadmap: implement in this order

Run only the tests for the current stage, e.g. `pytest tests/test_transforms.py -v`.
Commit each time a stage goes green.

| # | Implement | Tests | What you learn |
|---|-----------|-------|----------------|
| 1 | `features/transforms.py` | `test_transforms.py` | numpy vectorisation; why asinh not log |
| 2 | `data/aemo.py` | `test_aemo.py` | URLs, `requests`, headers, timeouts, status codes, caching, mocking an API in tests |
| 3 | `data/weather.py` | `test_weather.py` | JSON REST API with query params; separate network code from parsing; resampling |
| 4 | Prices: `python src/nemprice/data/newweb.py` (aemo.com.au blocks scripts); weather: `scripts/01_download_data.py --only weather`. **One month first** | (real data) | Reading real API errors; why NEMWEB instead of the website |
| 5 | `data/clean.py` | `test_clean.py` | datetime parsing, `groupby().resample()`, interval-end timestamps, the 00:00 trap |
| 6 | `notebooks/01_explore_raw.ipynb` | (by eye) | EDA: daily profile, negative prices, spikes, missing data |
| 7 | `data/split.py` | `test_split.py` | chronological splits; guarding the test set |
| 8 | `features/build.py` | `test_features.py` | time-aligned lags with merges (not `.shift`), pivots, information sets |
| 9 | `models/ols.py` | `test_ols.py` | OLS by linear algebra; checked against statsmodels to 1e-8 |
| 10 | `models/arx.py` | `test_models.py -k arx` | 48 per-interval regressions; the model interface |
| 11 | `evaluation/metrics.py` | `test_metrics.py` | MAE, RMSE, pinball, Brier, PR-AUC from formulas |
| 12 | `evaluation/backtest.py` | `test_backtest.py` | rolling-origin evaluation; proving there is no look-ahead |
| 13 | `evaluation/output.py` | `test_output.py` | writing to a shared contract |
| 14 | `scripts/04_run_backtest.py` naive then arx on `val` | (real) | first real result: rMAE of ARX vs seasonal naive |
| 15 | `models/lear.py` | `-k lear` | LASSO, standardisation, time-series CV |
| 16 | `models/quantile.py` | `-k quantile` | quantile regression, pinball loss, quantile crossing |
| 17 | `models/logistic.py` | `-k "logit or newton or sigmoid"` | Newton-Raphson MLE from scratch; class imbalance |

Stage 4 is where the real world arrives: the AEMO URL may have moved, a month may be missing, the
server may refuse requests without a User-Agent. That's expected; debug it.

## Rules that keep results valid (from the brief)

- **Information set:** forecasting day D+1 uses only data known at the end of day D. All lags ≥ 1 day.
  Demand only as a lag. Realised temperature stands in for a weather forecast (documented assumption).
- **No random k-fold.** Rolling origin only. Never shuffle time series.
- **Test year (Oct 2025 – Sep 2026) is locked** until the team freezes results (`--allow-test`).
- **Model on asinh scale; score on AUD/MWh.** Report MAE/RMSE relative to seasonal naive.
- **Spikes (> 300 AUD/MWh, ~1%):** Brier score and PR-AUC, never accuracy.
- **Regime breaks:** June 2022 suspension is dummied or excluded (`config.yaml: regime.handling`); write which in `docs/decisions.md`.

## Working with the team

Member D owns the frozen shared feature table. Once it is published, point
`scripts/04_run_backtest.py` at it. This repo's own pipeline is then your practice and a
cross-check. Every run writes `outputs/forecasts/{model}_{split}_{timestamp}.csv` in the exact
team schema (`src/nemprice/schema.py`), so central scoring (Diebold–Mariano, Model Confidence
Set) works on your files unchanged.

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

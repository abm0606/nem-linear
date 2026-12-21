# nem-linear: linear models for NEM electricity prices

Day-ahead forecasting of half-hourly electricity prices in Australia's National Electricity Market
(NSW, QLD, VIC, SA and TAS) using interpretable models:

- **ARX:** an autoregressive model with exogenous inputs (lagged price and demand, temperature
  and calendar features), with one regression per region and half-hour, estimated using an OLS
  solver implemented from scratch.
- **LEAR:** LASSO-estimated ARX with the previous day's price profile and time-series
  cross-validation to select the penalty.
- **Quantile ARX:** quantile regression for median forecasts and 50% and 90% prediction intervals.
- **Spike model:** logistic regression for P(price > 300 AUD/MWh), using scikit-learn for
  backtesting. A separate Newton–Raphson implementation supports the inference analysis.

The repository includes price and demand downloads from NEMWEB, aggregation from 5-minute to
30-minute intervals, weather features, chronological training/validation/test splits and
rolling-origin backtesting.

Read the [full report (PDF)](report/report.pdf) for the model methods,
diagnostics, forecast results and limitations. The compiled PDF is included in
the repository so you can read it without installing LaTeX or running the pipeline.

## Results (validation year: October 2024–September 2025)

Relative mean absolute error (rMAE) is the model's MAE divided by the MAE of a seasonal-naive
forecast (the same half-hour one week earlier). Lower is better; values below 1 improve on the
baseline. Bold values mark the best model in each region.

| Region | ARX | LEAR | Quantile ARX (median) |
|--------|-----|------|-----------------------|
| NSW1 | 0.625 | **0.584** | 0.611 |
| QLD1 | 0.647 | 0.634 | **0.632** |
| SA1  | 0.692 | 0.647 | **0.621** |
| TAS1 | 0.794 | 0.718 | **0.673** |
| VIC1 | 0.733 | 0.672 | **0.649** |

On validation data, the Quantile ARX 90% intervals cover 86–92% of observed prices across
regions. Spike-model PR-AUC ranges from 0.14 to 0.25; spikes account for about 1% of intervals.

Full validation and test results are generated in `outputs/figures/report/numbers.md`.

## Repository layout

```
nem-linear/
├── config/config.yaml        regions, dates, splits, URLs, lags and model options
├── data/                     (git-ignored) raw -> interim -> processed
├── docs/
│   ├── algo.md               objectives and estimation for each model
│   ├── decisions.md          log of modelling choices
│   └── data_dictionary.md    every column of the feature table
├── notebooks/                exploration only; reusable code goes into src/
├── outputs/
│   ├── forecasts/            one CSV per model run, shared output schema
│   ├── for_ray/              prediction and p-value exports for statistical comparisons
│   └── figures/report/       generated figures and numerical summaries
├── report/                   canonical an_binh_minh.tex report and preview wrapper
├── scripts/                  download, clean, build features, backtest, export, plot (01–06)
├── src/nemprice/
│   ├── config.py, schema.py  configuration loader and forecast output schema
│   ├── data/                 downloads, aggregation, timestamps, regimes and splits
│   ├── features/             asinh transform, targets, calendar, lags and weather
│   ├── models/               seasonal naive, OLS, ARX, LEAR, quantile and logistic models
│   └── evaluation/           metrics, rolling-origin backtesting and CSV output
└── tests/                    offline unit tests (pytest)
```

## Setup

Use Python 3.10 or later. Run all commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest
```

On Windows, activate the environment with `.venv\Scripts\activate.bat` in Command Prompt or
`.\.venv\Scripts\Activate.ps1` in PowerShell. The reproduction loops below use Bash syntax.

## Data

- **Prices and demand:** `src/nemprice/data/newweb.py` downloads 5-minute data
  (`TRADINGPRICE.RRP` and `DISPATCHREGIONSUM.TOTALDEMAND`) from NEMWEB via
  [NEMOSIS](https://github.com/UNSW-CEEM/NEMOSIS), then saves it in the AEMO CSV layout.
  The direct website client, `src/nemprice/data/aemo.py`, is retained but unused by the pipeline;
  the project encountered Cloudflare blocks when downloading from the AEMO website.
- **Weather:** the configured source is the 24-hour-ahead NCEP GFS temperature forecast from
  Open-Meteo's Previous Runs API, interpolated to half-hourly intervals. Long archive gaps are
  filled from `temperature_archive.parquet` when that file is available; otherwise the downloader
  retains interpolated values and prints a warning. The documented gaps fall in the training
  period (December 2023–January 2024).

The configured sample spans October 2021–September 2026 across all five regions. Timestamps use
NEM market time (AEST, UTC+10, without daylight saving). Data files are git-ignored; rerun the
download steps to rebuild them. Existing monthly price files are skipped unless `--overwrite`
is supplied.

## Running the pipeline

```bash
python src/nemprice/data/newweb.py --start 2022-01 --end 2022-01   # prices: try one month first
python src/nemprice/data/newweb.py                              # prices: all configured months
python scripts/01_download_data.py --only weather --source archive
python scripts/01_download_data.py --only weather --source forecast
python scripts/02_clean_data.py
python scripts/03_build_features.py
python scripts/04_run_backtest.py --model lear --split val
```

Available models: `naive`, `arx`, `lear`, `lear1d`, `lear_odd`, `lear_block4`, `qarx` and `logistic`.
The additional `lear*` options vary the lag or previous-day profile features.

Each backtest writes `outputs/forecasts/{model}_{split}_{timestamp}.csv` and prints a score table.
Use `--regions NSW1` to run a single region, `--refit-every N` to override the refit frequency,
or `--no-temperature` for a temperature ablation (saved with a `{model}-noweather` prefix).

## Reproduce the report and slide results

The current LaTeX report is [`report/an_binh_minh.tex`](report/an_binh_minh.tex).
Run `make report` to rebuild `report/report.pdf` for readers
(requires `latexmk` and a TeX distribution). See the [report instructions](report/README.md)
for the seven figures to upload to Overleaf and integration into the group report.

After setup, run the following commands to rebuild the data, backtests, statistical exports and
figures for the linear-models section. Download observed weather before forecast weather so the
downloader can fill long forecast-archive gaps. Full backtests, particularly LEAR and Quantile
ARX, can take substantial time.

Run the test-year commands only after model choices have been frozen.

```bash
# 1. Data: five years, five regions, plus weather
python src/nemprice/data/newweb.py
python scripts/01_download_data.py --only weather --source archive
python scripts/01_download_data.py --only weather --source forecast
python scripts/02_clean_data.py
python scripts/03_build_features.py

# 2. Validation backtests
for model in arx lear qarx logistic; do
  python scripts/04_run_backtest.py --model "$model" --split val
done
python scripts/04_run_backtest.py --model arx  --split val  --no-temperature
python scripts/04_run_backtest.py --model lear --split val  --no-temperature

# 3. Test backtests (after freezing model choices)
for model in arx lear qarx logistic; do
  python scripts/04_run_backtest.py --model "$model" --split test --allow-test
done
python scripts/04_run_backtest.py --model lear --split test --no-temperature --allow-test

# 4. Exports for Diebold–Mariano comparisons and multiple testing -> outputs/for_ray/
python scripts/05_export_for_ray.py

# 5. Figures and numerical summaries -> outputs/figures/report/
python scripts/06_make_figures.py

# Run the analysis notebook and save its outputs
jupyter nbconvert --to notebook --execute --inplace linear_models.ipynb
```

The export and figure scripts select the latest timestamped forecast CSV for each model and
split. Use runs with consistent settings and all five regions when reproducing the reported
results. A separate `naive` backtest is optional: relative scores and figures derive the baseline
from the seven-day price lag. Running `naive` on the test split also adds its prediction export.

## Evaluation rules

- **Information set:** forecasts for day D+1 use price and demand lags of at least one day,
  calendar features and the configured 24-hour-ahead GFS temperature forecasts. Weather gap
  handling is described above. The separate driver-inference analysis uses contemporaneous
  demand on pre-test data; it is not the predictive spike backtest.
- **Chronological evaluation:** training is October 2021–September 2024; validation is
  October 2024–September 2025; test is October 2025–September 2026. Backtests use an expanding
  training window with weekly refits by default, incorporating only days before each refit.
  LEAR uses time-series cross-validation, without shuffling.
- **Test access:** test backtests require `--allow-test` after model choices are frozen.
- **Price scale:** price models fit `asinh(price / scale)` and predictions are transformed back
  to AUD/MWh for MAE and RMSE. Statistical prediction exports use `asinh(price)`.
- **Spikes (> 300 AUD/MWh):** evaluate probabilities with Brier score and PR-AUC.
- **Regime breaks:** `data.regime.handling` in `config/config.yaml` controls treatment of the
  June 2022 suspension window; the default adds a dummy for 12–24 June 2022.

See [model algorithms](docs/algo.md), the [data dictionary](docs/data_dictionary.md) and the
[modelling decision log](docs/decisions.md) for supporting details.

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

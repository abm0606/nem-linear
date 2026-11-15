# Data dictionary

Fill this in as you build `features.parquet`. One row per column. "Known at" says when the value
is available relative to the forecast made at the end of day D for day D+1.

| Column | Type | Unit | Source | Known at | Description |
|--------|------|------|--------|----------|-------------|
| region | str | – | AEMO | – | NSW1, QLD1, VIC1, SA1, TAS1 |
| settlement_time | datetime | AEST | AEMO | – | END of the 30-min interval |
| date | datetime (midnight) | AEST | derived | – | trading day of the interval (interval ending 00:00 belongs to the previous day) |
| interval | int | 1..48 | derived | – | 1 = 00:00–00:30, 48 = 23:30–24:00 |
| rrp | float | AUD/MWh | AEMO | target | mean of the six 5-min regional reference prices |
| demand | float | MW | AEMO | target time; use lags only | mean TOTALDEMAND |
| n_obs | int | count | derived | – | 5-min rows in the interval (6 if complete) |
| suspension | int 0/1 | – | config | known | June 2022 suspension window |
| fy | int | year | derived | known | financial year (ends 30 June), proxies the price-cap regime |
| y | float | asinh(AUD/MWh) | derived | target | modelling target |
| spike | int 0/1 | – | derived | target | rrp > 300 |
| y_lag1d … | float | asinh | derived | end of D | y at the same half-hour 1, 2, 3, 7 days earlier |
| demand_lag1d … | float | MW | derived | end of D | |
| y_prev_i01 … i48 | float | asinh | derived | end of D | all 48 values of day D (LEAR) |
| temperature | float | °C | Open-Meteo | proxy for forecast | capital-city temperature at settlement_time |
| dow, is_weekend, month | int | – | derived | known | calendar |

"""Fixed contracts from the project brief.  (Provided: these must not change.)

Anything a teammate relies on lives here, so every module agrees on names.
"""

INTERVALS_PER_DAY = 48  # 30-minute intervals; interval 1 ends 00:30, interval 48 ends 00:00 next day

# Brief, Section 7: one CSV per model run, exactly these columns in this order.
OUTPUT_COLUMNS = [
    "date",      # trading day of the target interval (YYYY-MM-DD)
    "interval",  # 1..48
    "region",    # NSW1, QLD1, VIC1, SA1, TAS1
    "model",     # e.g. "arx", "lear", "qarx", "logit"
    "y_true",    # realised price, AUD/MWh (original scale, not asinh)
    "y_hat",     # point forecast, AUD/MWh
    "q05", "q25", "q50", "q75", "q95",  # quantile forecasts, AUD/MWh (blank if unsupported)
    "p_spike",   # P(price > spike threshold), blank if unsupported
]

QUANTILE_COLUMNS = ["q05", "q25", "q50", "q75", "q95"]

# Column names used throughout the cleaned / feature tables
TIME_COL = "settlement_time"   # END of the 30-min interval, AEST (naive timestamps)
PRICE_COL = "rrp"              # AUD/MWh
DEMAND_COL = "demand"          # MW
TARGET_COL = "y"               # asinh-transformed price
SPIKE_COL = "spike"            # 0/1: price > threshold

import numpy as np
import pandas as pd
import pytest

from nemprice.evaluation.output import to_output_frame, write_output
from nemprice.schema import OUTPUT_COLUMNS


def backtest_like(n_days=2):
    dates = np.repeat(pd.date_range("2024-10-01", periods=n_days).to_numpy(), 48)
    return pd.DataFrame({
        "region": "NSW1",
        "date": dates,
        "interval": np.tile(np.arange(1, 49), n_days),
        "rrp": np.linspace(-20, 500, 48 * n_days),
        "y_hat": 100.0,
        "settlement_time": pd.NaT,   # extra columns must be dropped
    })


def test_schema_columns_exact_and_ordered():
    out = to_output_frame(backtest_like(), "arx")
    assert list(out.columns) == OUTPUT_COLUMNS
    assert (out["model"] == "arx").all()
    np.testing.assert_allclose(out["y_true"], backtest_like()["rrp"])


def test_unsupported_columns_are_blank():
    out = to_output_frame(backtest_like(), "arx")
    assert out[["q05", "q25", "q50", "q75", "q95", "p_spike"]].isna().all().all()


def test_date_is_iso_string():
    out = to_output_frame(backtest_like(), "arx")
    assert out["date"].iloc[0] == "2024-10-01"


def test_rejects_bad_interval():
    bad = backtest_like()
    bad.loc[0, "interval"] = 0
    with pytest.raises(ValueError):
        to_output_frame(bad, "arx")


def test_rejects_duplicate_rows():
    df = backtest_like()
    with pytest.raises(ValueError):
        to_output_frame(pd.concat([df, df.iloc[:1]]), "arx")


def test_write_and_read_back(tmp_path):
    out = to_output_frame(backtest_like(), "arx")
    path = write_output(out, tmp_path, "arx_val_test")
    assert path.name == "arx_val_test.csv"
    back = pd.read_csv(path)
    assert list(back.columns) == OUTPUT_COLUMNS
    assert len(back) == len(out)
    assert back["q05"].isna().all()

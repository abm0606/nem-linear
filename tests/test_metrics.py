import numpy as np
import pandas as pd
import pytest

from nemprice.evaluation import metrics as M
from nemprice.schema import OUTPUT_COLUMNS, QUANTILE_COLUMNS


def test_mae_rmse_by_hand():
    y, yhat = np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 5.0])
    assert M.mae(y, yhat) == pytest.approx(1.0)
    assert M.rmse(y, yhat) == pytest.approx(np.sqrt(5 / 3))


def test_metrics_ignore_nan_pairs():
    y, yhat = np.array([1.0, np.nan, 3.0]), np.array([2.0, 2.0, np.nan])
    assert M.mae(y, yhat) == pytest.approx(1.0)


def test_pinball_by_hand():
    assert M.pinball_loss([10.0], [8.0], 0.9) == pytest.approx(1.8)
    assert M.pinball_loss([10.0], [12.0], 0.9) == pytest.approx(0.2)
    assert M.pinball_loss([10.0], [12.0], 0.5) == pytest.approx(0.5 * M.mae([10.0], [12.0]))


def test_pinball_is_minimised_by_the_true_quantile():
    rng = np.random.default_rng(0)
    y = rng.normal(size=50_000)
    tau = 0.9
    q_true = np.quantile(y, tau)
    assert M.pinball_loss(y, np.full_like(y, q_true), tau) < M.pinball_loss(y, np.full_like(y, q_true + 0.3), tau)
    assert M.pinball_loss(y, np.full_like(y, q_true), tau) < M.pinball_loss(y, np.full_like(y, q_true - 0.3), tau)


def test_mean_pinball_averages_over_quantiles():
    y = np.array([10.0])
    Q = np.array([[8.0, 12.0]])
    assert M.mean_pinball_loss(y, Q, [0.9, 0.9]) == pytest.approx((1.8 + 0.2) / 2)


def test_coverage():
    assert M.coverage([1, 5, 10], [0, 0, 0], [2, 6, 9]) == pytest.approx(2 / 3)


def test_brier_by_hand_and_base_rate():
    assert M.brier_score([0, 1], [0.0, 1.0]) == 0.0
    y = np.r_[np.zeros(99), 1]
    assert M.brier_score(y, np.full(100, 0.01)) == pytest.approx(0.01 * 0.99)


def test_pr_auc_perfect_and_random():
    y = np.r_[np.zeros(990), np.ones(10)]
    assert M.pr_auc(y, y) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    assert M.pr_auc(y, rng.uniform(size=1000)) < 0.1


def test_relative():
    assert M.relative(8.0, 10.0) == pytest.approx(0.8)


@pytest.mark.parametrize("optional", [False, True])
def test_score_table(optional, monkeypatch):
    monkeypatch.setattr(M, "load_config", lambda: {"targets": {"spike_threshold": 300.0}})
    out = pd.DataFrame({
        "region": ["NSW1"] * 3 + ["SA1"] * 3,
        "model": ["arx"] * 6,
        "y_true": [0.0, 400.0, np.nan, 100.0, 300.0, 400.0],
        "y_hat": [10.0, 380.0, 100.0, 90.0, np.nan, 370.0],
    }).reindex(columns=OUTPUT_COLUMNS)
    if optional:
        out.loc[:2, QUANTILE_COLUMNS] = [
            [-10, -5, 0, 5, 10],
            [350, 375, 400, 425, 450],
            [0, 0, 0, 0, 0],
        ]
        out.loc[:2, "p_spike"] = [0.1, 0.8, 0.99]

    scores = M.score_table(out).set_index("region")
    assert scores.index.tolist() == ["NSW1", "SA1"]
    assert scores["n"].tolist() == [3, 3]
    assert scores.loc["NSW1", "mae"] == pytest.approx(15)
    assert scores.loc["NSW1", "rmse"] == pytest.approx(np.sqrt(250))
    assert scores.loc["SA1", "mae"] == pytest.approx(20)
    assert scores.loc["SA1", "rmse"] == pytest.approx(np.sqrt(500))

    optional_cols = ["mean_pinball_loss", "coverage_90", "brier_score", "pr_auc"]
    assert scores.loc["SA1", optional_cols].isna().all()
    if optional:
        assert scores.loc["NSW1", "mean_pinball_loss"] == pytest.approx(2.1)
        assert scores.loc["NSW1", "coverage_90"] == 1.0
        assert scores.loc["NSW1", "brier_score"] == pytest.approx(0.025)
        assert scores.loc["NSW1", "pr_auc"] == 1.0
    else:
        assert scores[optional_cols].isna().all().all()

    assert len(M.score_table(out, by=["region", "model"])) == 2
    overall = M.score_table(out, by=[])
    assert overall.loc[0, "n"] == 6
    assert overall.loc[0, "mae"] == pytest.approx(17.5)
    assert M.score_table(out.iloc[:0]).empty


def test_score_table_partial_forecasts_and_spike_threshold(monkeypatch):
    monkeypatch.setattr(M, "load_config", lambda: {"targets": {"spike_threshold": 100.0}})
    out = pd.DataFrame({
        "region": ["NSW1"] * 3,
        "y_true": [100.0, 150.0, 200.0],
        "y_hat": [np.nan] * 3,
        "q05": [90.0, np.nan, 190.0],
        "q95": [110.0, 160.0, 195.0],
        "p_spike": [0.1, 0.9, np.nan],
    }).reindex(columns=OUTPUT_COLUMNS)

    scores = M.score_table(out).iloc[0]
    assert scores["n"] == 3
    assert np.isnan(scores["mae"]) and np.isnan(scores["rmse"])
    assert scores["mean_pinball_loss"] == pytest.approx((0.5 + 23 / 12) / 2)
    assert scores["coverage_90"] == pytest.approx(0.5)
    assert scores["brier_score"] == pytest.approx(0.01)
    assert scores["pr_auc"] == 1.0

import numpy as np
import pytest

from nemprice.evaluation import metrics as M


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


@pytest.mark.skip(reason="EXERCISE: write this test yourself, then remove the skip")
def test_score_table():
    # Build a tiny output-schema DataFrame with two regions where you can compute MAE by hand,
    # call M.score_table(out), and assert the numbers. Also check that it doesn't crash when
    # q05..q95 and p_spike are all blank (NaN).
    raise NotImplementedError

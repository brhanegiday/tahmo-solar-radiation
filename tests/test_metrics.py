"""Sanity tests — fast, no data needed."""

import numpy as np

from tahmo.validation import abs_mbe, competition_score, mbe, rmse


def test_mbe_signed():
    y = np.array([1.0, 2.0, 3.0])
    yhat = np.array([1.5, 2.5, 3.5])
    assert mbe(y, yhat) == 0.5


def test_abs_mbe_nonnegative():
    rng = np.random.default_rng(0)
    y = rng.normal(size=1000)
    yhat = rng.normal(size=1000)
    assert abs_mbe(y, yhat) >= 0


def test_rmse_zero_when_perfect():
    y = np.array([1.0, 2.0, 3.0])
    assert rmse(y, y) == 0.0


def test_competition_score_keys():
    y = np.array([1.0, 2.0, 3.0])
    yhat = np.array([1.1, 1.9, 3.2])
    out = competition_score(y, yhat)
    assert set(out.keys()) == {"abs_mbe", "rmse", "weighted"}
    assert out["weighted"] == 0.5 * out["abs_mbe"] + 0.5 * out["rmse"]

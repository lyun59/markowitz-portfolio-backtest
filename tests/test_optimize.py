import numpy as np
import pytest

from mvport import optimize


def test_min_variance_two_assets_matches_closed_form():
    s1, s2, rho = 0.02, 0.03, 0.3
    S = np.array([[s1**2, rho * s1 * s2], [rho * s1 * s2, s2**2]])
    w = optimize.min_variance(S)
    w1 = (s2**2 - rho * s1 * s2) / (s1**2 + s2**2 - 2 * rho * s1 * s2)
    assert w == pytest.approx([w1, 1 - w1], abs=1e-6)


def test_min_variance_is_long_only():
    # asset 2 is a noisier copy of asset 1: the unconstrained solution would short it
    S = np.array([[1.0, 0.9], [0.9, 1.0]]) * np.outer([0.01, 0.02], [0.01, 0.02])
    w = optimize.min_variance(S)
    assert w.min() >= 0 and w.sum() == pytest.approx(1)
    assert w == pytest.approx([1, 0], abs=1e-6)


def test_mean_variance_respects_the_cap_and_ranks_by_return():
    S = np.diag([0.02, 0.02, 0.02, 0.02, 0.02]) ** 2
    mu = np.array([0.004, 0.003, 0.002, 0.001, 0.0])
    w = optimize.mean_variance(mu, S, gamma=0.1, cap=0.3)
    assert w.sum() == pytest.approx(1)
    assert w.max() <= 0.3 + 1e-6
    assert w[:3] == pytest.approx([0.3, 0.3, 0.3], abs=1e-5)
    assert np.all(np.diff(w) <= 1e-8)


def test_high_risk_aversion_tends_to_min_variance():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((300, 5)) * [0.01, 0.012, 0.015, 0.02, 0.03]
    S, mu = np.cov(X, rowvar=False), X.mean(axis=0)
    assert optimize.mean_variance(mu, S, gamma=1e6, cap=1.0) == pytest.approx(optimize.min_variance(S), abs=1e-3)


def test_infeasible_cap_is_rejected():
    with pytest.raises(ValueError):
        optimize.mean_variance(np.zeros(3), np.eye(3), gamma=1.0, cap=0.3)


def test_clean_drops_dust_and_renormalises():
    w = optimize.clean(np.array([0.5, 0.49995, 5e-5]))
    assert w[2] == 0 and w.sum() == pytest.approx(1)

import numpy as np
import pytest

from convex_classification.monotone_activation import Model, activation, convex_loss
from convex_classification.optim import SolverOptions, newton_cg


def _problem(K, seed=0, n=50, d=4, lam=0.7):
    rng = np.random.default_rng(seed)
    X = np.c_[rng.normal(size=(n, d)), np.ones(n)]      # final bias column of ones
    y = np.arange(n) % K                                 # every class present
    m = Model(X, y, lam)
    return m, rng.normal(size=m.shape), rng.normal(size=m.shape)


@pytest.mark.parametrize('K', [2, 4])
def test_gradient_matches_finite_differences(K):
    m, w, v = _problem(K)
    e = 1e-6
    fd = (m.value(w + e*v) - m.value(w - e*v))/(2*e)
    assert abs(np.sum(m.gradient(w)*v) - fd) < 1e-6*(1 + abs(fd))


@pytest.mark.parametrize('K', [2, 4])
def test_hvp_matches_finite_differences_of_gradient(K):
    m, w, v = _problem(K)
    e = 1e-6
    fd = (m.gradient(w + e*v) - m.gradient(w - e*v))/(2*e)
    np.testing.assert_allclose(m.hvp(w, v), fd, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize('K', [2, 4])
def test_hessian_is_symmetric_and_positive_definite(K):
    m, w, v = _problem(K)
    u = np.random.default_rng(1).normal(size=m.shape)
    assert np.sum(v*m.hvp(w, v)) > 0
    assert np.isclose(np.sum(u*m.hvp(w, v)), np.sum(v*m.hvp(w, u)))


@pytest.mark.parametrize('K', [2, 3])
def test_bias_is_not_penalized(K):
    m, w, _ = _problem(K)
    m0 = Model(m.X, m.y if K == 2 else m.y.argmax(1), 0.0)      # lam = 0
    w2 = w.copy(); w2[-1] += 5.0                                 # change bias only
    assert np.isclose(m.value(w) - m0.value(w), m.value(w2) - m0.value(w2))


def test_loss_derivative_is_activation_minus_label():
    u = np.linspace(-5, 5, 11); e = 1e-6
    for y in (0.0, 1.0):
        fd = (convex_loss(u + e, y) - convex_loss(u - e, y))/(2*e)
        np.testing.assert_allclose(fd, activation(u) - y, atol=1e-8)


@pytest.mark.parametrize('K', [2, 4])
def test_newton_cg_reaches_stationarity(K):
    m, _, _ = _problem(K)
    r = newton_cg(m, options=SolverOptions(gradient_atol=1e-8))
    assert r.converged and np.linalg.norm(m.gradient(r.weights)) <= 1e-8
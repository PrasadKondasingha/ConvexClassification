import numpy as np
import pytest

from convex_classification.binary_logistic import BinaryLogistic
from convex_classification.gauge import class_basis, project_gauge
from convex_classification.multiclass import SoftmaxRegression


@pytest.mark.parametrize("multiclass", [False, True])
def test_derivatives_are_directional_derivatives_and_symmetric(multiclass):
    rng = np.random.default_rng(15)
    X = np.column_stack([rng.normal(size=(11, 4)), np.ones(11)])
    y = np.arange(11) % (3 if multiclass else 2)
    model = SoftmaxRegression(X, y, 0.3) if multiclass else BinaryLogistic(X, y, 0.3)
    w = rng.normal(size=model.shape) * 0.2
    v = rng.normal(size=model.shape)
    t = rng.normal(size=model.shape)
    w = model.project(w)
    v = model.project(v)
    t = model.project(t)
    h = 1e-5
    slope = (model.value(w + h * v) - model.value(w - h * v)) / (2 * h)
    assert slope == pytest.approx(np.sum(model.gradient(w) * v), abs=2e-8)
    numerical = (model.gradient(w + h * v) - model.gradient(w - h * v)) / (2 * h)
    np.testing.assert_allclose(model.hvp(w, v), numerical, atol=2e-8)
    assert np.sum(t * model.hvp(w, v)) == pytest.approx(
        np.sum(v * model.hvp(w, t)), abs=1e-10
    )
    assert np.sum(v * model.hvp(w, v)) >= 0


def test_binary_hand_calculation_and_bias_mask():
    model = BinaryLogistic([[-1, 1], [1, 1]], [0, 1], 0.1)
    w = np.zeros(2)
    assert model.value(w) == pytest.approx(2 * np.log(2))
    np.testing.assert_allclose(model.gradient(w), [-1, 0])
    np.testing.assert_allclose(model.hvp(w, np.array([2.0, 4.0])), [1.2, 2])
    w = np.array([1.0, 5.0])
    no_penalty = BinaryLogistic(model.X, model.y, 0)
    assert model.value(w) - no_penalty.value(w) == pytest.approx(0.05)
    np.testing.assert_allclose(model.gradient(w) - no_penalty.gradient(w), [0.1, 0])


def test_large_binary_scores_preserve_small_correct_loss_and_curvature():
    model = BinaryLogistic([[1, 1]], [1], 0)
    assert model.value(np.array([40.0, 0])) > 0
    assert model.gradient(np.array([40.0, 0]))[0] < 0
    assert model.hvp(np.array([40.0, 0]), np.array([1.0, 0]))[0] > 0
    for score in [-1000.0, 1000.0]:
        assert np.isfinite(model.value(np.array([score, 0])))
        assert np.all(np.isfinite(model.gradient(np.array([score, 0]))))


def test_softmax_shift_invariance_and_bias_penalty():
    X = np.array([[2.0, 1.0], [-1.0, 1.0], [0.0, 1.0]])
    W = np.array([[2.0, -1.0, 0.0], [1.0, 3.0, -4.0]])
    model = SoftmaxRegression(X, [0, 1, 2], 0)
    shifted = W + np.array([[1000.0], [-300.0]])
    np.testing.assert_allclose(
        model.probabilities(W), model.probabilities(shifted), atol=1e-13
    )
    assert model.value(W) == pytest.approx(model.value(shifted), abs=1e-12)
    penalized = SoftmaxRegression(X, [0, 1, 2], 0.2)
    assert penalized.value(W) - model.value(W) == pytest.approx(0.5)
    assert np.all(np.isfinite(model.probabilities(W * 1000)))
    np.testing.assert_allclose(model.probabilities(W).sum(axis=1), 1)


def test_gauge_basis_and_projected_derivatives_do_not_mutate_inputs():
    Q = class_basis(4)
    np.testing.assert_allclose(Q.T @ Q, np.eye(3), atol=1e-15)
    np.testing.assert_allclose(Q.T @ np.ones(4), 0, atol=1e-15)
    W = np.arange(12.0).reshape(3, 4)
    original = W.copy()
    P = project_gauge(W)
    np.testing.assert_array_equal(W, original)
    np.testing.assert_allclose(P.sum(axis=1), 0, atol=1e-14)
    np.testing.assert_allclose(project_gauge(P), P, atol=1e-14)
    model = SoftmaxRegression(
        [[1, 2, 1], [2, 1, 1], [-1, 1, 1], [0, -1, 1]], [0, 1, 2, 3], 0.1
    )
    reduced = model.reduced()
    U = np.arange(9.0).reshape(3, 3) / 20
    T = np.ones_like(U)
    h = 1e-5
    np.testing.assert_allclose(
        reduced.hvp(U, T),
        (reduced.gradient(U + h * T) - reduced.gradient(U - h * T)) / (2 * h),
        atol=1e-8,
    )
    np.testing.assert_allclose(reduced.expand(U).sum(axis=1), 0, atol=1e-15)


@pytest.mark.parametrize("factory", [BinaryLogistic, SoftmaxRegression])
def test_invalid_shapes_and_missing_bias_are_rejected(factory):
    with pytest.raises(ValueError):
        factory([[1, 1], [2, 1]], [0], 0.1)
    with pytest.raises(ValueError):
        factory([[1, 0], [2, 0]], [0, 1], 0.1)
    with pytest.raises(ValueError):
        factory([[1, 1], [2, 1]], [0, 1], -1)
    with pytest.raises(ValueError):
        factory([[float("nan"), 1]], [0], 0.1)

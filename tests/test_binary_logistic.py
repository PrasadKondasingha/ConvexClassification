import math

import numpy as np
import pytest

from convex_classification.binary_logistic import BinaryLogistic, sigmoid, softplus


def test_sigmoid():
    assert sigmoid(0) == 0.5

    assert abs(sigmoid(2) - 0.8807970779778823) < 1e-12

    assert abs(sigmoid(-2) - 0.11920292202211755) < 1e-12

    print("PASS: sigmoid")


def test_sigmoid_stability():
    assert sigmoid(1000) == 1.0
    assert sigmoid(-1000) == 0.0

    print("PASS: sigmoid stability")


def test_softplus():
    assert abs(softplus(0) - math.log(2)) < 1e-12

    assert abs(softplus(2) - 2.1269280110429725) < 1e-12

    print("PASS: softplus")


def test_softplus_stability():
    assert softplus(1000) == 1000.0
    assert softplus(-1000) == 0.0

    print("PASS: softplus stability")


def test_binary_loss():
    assert (
        abs(BinaryLogistic([[2, 1]], [1], 0).value([1, 0]) - 0.1269280110429725) < 1e-12
    )

    assert (
        abs(BinaryLogistic([[2, 1]], [0], 0).value([1, 0]) - 2.1269280110429725) < 1e-12
    )

    print("PASS: binary loss")


def test_binary_loss_stability():
    # Confident correct predictions
    assert BinaryLogistic([[1000, 1]], [1], 0).value([1, 0]) == 0.0
    assert BinaryLogistic([[-1000, 1]], [0], 0).value([1, 0]) == 0.0

    # Confident incorrect predictions
    assert BinaryLogistic([[1000, 1]], [0], 0).value([1, 0]) == 1000.0
    assert BinaryLogistic([[-1000, 1]], [1], 0).value([1, 0]) == 1000.0

    # Verify that tiny positive losses are preserved
    assert BinaryLogistic([[40, 1]], [1], 0).value([1, 0]) > 0.0

    print("PASS: binary loss stability")


def test_binary_objective():
    X = [[-1.0, 1.0], [1.0, 1.0]]

    y = [0, 1]
    w = [2.0, 0.0]
    lam = 0.1

    result = BinaryLogistic(X, y, lam).value(w)

    expected = 0.453856022085945

    assert abs(result - expected) < 1e-12

    print("PASS: binary objective")


def test_zero_initialization():
    X = [[-1.0, 1.0], [1.0, 1.0]]

    y = [0, 1]
    w = [0.0, 0.0]

    result = BinaryLogistic(X, y, 0.1).value(w)

    assert abs(result - 2 * math.log(2)) < 1e-12

    print("PASS: zero initialization")


def test_predictions():
    X = [[-1.0, 1.0], [1.0, 1.0]]

    w = [2.0, 0.0]

    model = BinaryLogistic(X, [0, 1])
    probabilities = model.probabilities(w)
    predictions = model.predict(w)

    assert probabilities[0] < 0.5
    assert probabilities[1] > 0.5

    np.testing.assert_array_equal(predictions, [0, 1])

    print("PASS: predictions")


@pytest.mark.parametrize("dtype", [bool, np.uint8, np.int64, np.float64])
def test_label_dtypes_give_the_same_loss_and_derivatives(dtype):
    X = [[-2, 1], [2, 1]]
    model = BinaryLogistic(X, np.array([0, 1], dtype=dtype), 0)
    w = np.array([1.0, 0.0])
    assert model.value(w) == pytest.approx(2 * math.log1p(math.exp(-2)))
    np.testing.assert_allclose(model.gradient(w), [-4 * sigmoid(-2), 0], atol=1e-15)


@pytest.mark.parametrize("score", [-40.0, 0.0, 40.0, -1000.0, 1000.0])
def test_curvature_matches_analytic_logistic_curvature(score):
    model = BinaryLogistic([[1, 1]], [1], 0)
    tail = math.exp(-abs(score))
    expected = tail / (1 + tail) ** 2
    with np.errstate(over="raise", invalid="raise"):
        actual = model.hvp([score, 0], [1, 0])
    np.testing.assert_allclose(actual, [expected, expected], rtol=1e-14, atol=0)

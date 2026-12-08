from convex_classification import regularization


def test_regularization():
    w = [2.0, 3.0, 5.0]
    lam = 0.1

    result = regularization.regularization(w, lam)

    assert abs(result - 0.65) < 1e-9

    # Changing bias must not affect the penalty.
    w2 = [2.0, 3.0, 100.0]

    assert regularization.regularization(w, lam) == regularization.regularization(w2, lam)

    # No regularization.
    assert regularization.regularization(w, 0.0) == 0.0

    print("PASS: regularization")


def test_regularization_gradient():
    w = [2.0, 3.0, 5.0]
    lam = 0.1

    expected = [0.2, 0.3, 0.0]

    result = regularization.regularization_gradient(w, lam)

    for actual, target in zip(result, expected):
        assert abs(actual - target) < 1e-9

    print("PASS: regularization_gradient")


def test_regularization_hvp():
    v = [1.0, -2.0, 4.0]
    lam = 0.1

    expected = [0.1, -0.2, 0.0]

    result = regularization.regularization_hvp(v, lam)

    for actual, target in zip(result, expected):
        assert abs(actual - target) < 1e-9

    print("PASS: regularization_hvp")


from convex_classification import regularization
from convex_classification.numerical_verification import numerical_gradient


def test_numerical_gradient():
    w = [2.0, 3.0, 5.0]
    lam = 0.1

    analytical = regularization.regularization_gradient(w, lam)

    numerical = numerical_gradient(lambda w: regularization.regularization(w, lam), w)

    for a, n in zip(analytical, numerical, strict=True):
        assert abs(a - n) < 1e-8

    print("PASS: numerical gradient verification")

from convex_classification.preprocessing import (
    augment_bias,
    fit_standardizer,
    standarize,
)


def test_fit_standardizer():
    X = [[2, 10], [4, 20], [6, 30], [8, 40]]

    means, stds = fit_standardizer(X)

    assert means == [5.0, 25.0]

    assert abs(stds[0] - 5**0.5) < 1e-9
    assert abs(stds[1] - 125**0.5) < 1e-9

    print("PASS: fit_standardizer")

def test_constant_feature():
    X = [
        [2, 10],
        [4, 10],
        [6, 10]
    ]

    means, stds = fit_standardizer(X)

    assert means == [4.0, 10.0]
    assert stds[1] == 1.0

    Z = standarize(X, means, stds)

    assert all(row[1] == 0.0 for row in Z)

    print("PASS: constant feature")

def test_standardize():
    X = [[2, 10], [4, 20], [6, 30], [8, 40]]

    means, stds = fit_standardizer(X)
    Z = standarize(X, means, stds)

    N = len(Z)
    D = len(Z[0])

    for j in range(D):
        mean = sum(row[j] for row in Z) / N

        variance = sum((row[j] - mean) ** 2 for row in Z) / N

        assert abs(mean) < 1e-9
        assert abs(variance - 1.0) < 1e-9

    print("PASS: standardize")


def test_unseen_data():
    X_train = [[2, 10], [4, 20], [6, 30], [8, 40]]

    X_test = [[10, 50]]

    means, stds = fit_standardizer(X_train)
    Z_test = standarize(X_test, means, stds)

    assert abs(Z_test[0][0] - 5**0.5) < 1e-9
    assert abs(Z_test[0][1] - 5**0.5) < 1e-9

    print("PASS: unseen data")


def test_augment_bias():
    X = [[2, 10], [4, 20]]

    expected = [[2, 10, 1.0], [4, 20, 1.0]]

    result = augment_bias(X)

    assert result == expected
    assert len(result) == len(X)
    assert len(result[0]) == len(X[0]) + 1

    print("PASS: augment_bias")

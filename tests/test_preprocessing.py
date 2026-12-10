import numpy as np
import pytest

from convex_classification.preprocessing import (
    augment_bias,
    calculate_mean,
    calculate_std,
    fit_standardizer,
    standardize,
    standardize_row,
    standardize_value,
)


@pytest.mark.parametrize("function", [fit_standardizer, augment_bias])
@pytest.mark.parametrize("matrix", [[], [[]], [[1], [2, 3]], [[float("inf")]], [["1"]]])
def test_invalid_feature_matrix(function, matrix):
    with pytest.raises(ValueError):
        function(matrix)


@pytest.mark.parametrize(
    "means,stds",
    [
        ([], [1]),
        ([0], []),
        ([0], [0]),
        ([0], [-1]),
        ([float("nan")], [1]),
        ([0], [float("inf")]),
    ],
)
def test_invalid_scaling_statistics(means, stds):
    with pytest.raises(ValueError):
        standardize([[1]], means, stds)
    with pytest.raises(ValueError):
        standardize_row([1], means, stds)


def test_scaling_value_rejects_zero_standard_deviation():
    with pytest.raises(ValueError):
        standardize_value(1, 0, 0)


def test_column_statistics_reject_invalid_row_count_and_column():
    with pytest.raises(ValueError):
        calculate_mean([[1], [2]], 0, 0)
    with pytest.raises(ValueError):
        calculate_std([[1], [2]], 0, 3, 1.5)
    with pytest.raises(ValueError):
        calculate_mean([[1], [2]], -1, 2)


def test_bias_augmentation_accepts_arrays_without_changing_inputs():
    matrix = np.array([[2.0, 3.0], [4.0, 5.0]])
    original = matrix.copy()
    assert augment_bias(matrix) == [[2.0, 3.0, 1.0], [4.0, 5.0, 1.0]]
    np.testing.assert_array_equal(matrix, original)


def test_fit_standardizer():
    X = [[2, 10], [4, 20], [6, 30], [8, 40]]

    means, stds = fit_standardizer(X)

    assert means == [5.0, 25.0]

    assert abs(stds[0] - 5**0.5) < 1e-9
    assert abs(stds[1] - 125**0.5) < 1e-9

    print("PASS: fit_standardizer")


def test_constant_feature():
    X = [[2, 10], [4, 10], [6, 10]]

    means, stds = fit_standardizer(X)

    assert means == [4.0, 10.0]
    assert stds[1] == 1.0

    Z = standardize(X, means, stds)

    assert all(row[1] == 0.0 for row in Z)

    print("PASS: constant feature")


def test_standardize():
    X = [[2, 10], [4, 20], [6, 30], [8, 40]]

    means, stds = fit_standardizer(X)
    Z = standardize(X, means, stds)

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
    Z_test = standardize(X_test, means, stds)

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

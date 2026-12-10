from math import isfinite
from numbers import Integral, Real


def _finite_number(value, name):
    if not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{name} must be a finite real number")


def _feature_matrix(X):
    try:
        rows = [list(row) for row in X]
    except TypeError as error:
        raise ValueError("X must be a matrix of feature rows") from error
    if not rows or not rows[0]:
        raise ValueError("X must contain at least one row and one feature")
    for row in rows:
        if len(row) != len(rows[0]):
            raise ValueError("all feature rows must have the same length")
        for value in row:
            _finite_number(value, "feature value")
    return rows


def _scaling_statistics(means, stds, dimensions):
    try:
        means, stds = list(means), list(stds)
    except TypeError as error:
        raise ValueError("means and stds must be vectors") from error
    if len(means) != dimensions or len(stds) != dimensions:
        raise ValueError("means and stds must match the feature count")
    for mean in means:
        _finite_number(mean, "mean")
    for std in stds:
        _finite_number(std, "standard deviation")
        if std <= 0:
            raise ValueError("standard deviations must be positive")
    return means, stds


def standardize(X, means, stds):
    X = _feature_matrix(X)
    means, stds = _scaling_statistics(means, stds, len(X[0]))
    standardized_data = []

    for row in X:
        standardized_data.append(standardize_row(row, means, stds))
    return standardized_data


def augment_bias(X):
    X = _feature_matrix(X)
    return [row + [1.0] for row in X]


# Calculate population statistics; constant features use a scale of one.
def fit_standardizer(X):
    X = _feature_matrix(X)
    N = len(X)
    D = len(X[0])

    means = []
    stds = []

    for j in range(D):
        mean = _column_mean(X, j, N)
        means.append(mean)

        std = _column_std(X, j, N, mean)

        if std == 0:
            std = 1.0

        stds.append(std)

    return means, stds


def standardize_row(row, means, stds):
    row = _feature_matrix([row])[0]
    means, stds = _scaling_statistics(means, stds, len(row))
    new_row = []

    for j in range(len(row)):
        new_row.append(standardize_value(row[j], means[j], stds[j]))

    return new_row


def standardize_value(value, mean, std):
    _finite_number(value, "feature value")
    _finite_number(mean, "mean")
    _finite_number(std, "standard deviation")
    if std <= 0:
        raise ValueError("standard deviation must be positive")
    return (value - mean) / std


def _validate_column(X, column, N):
    X = _feature_matrix(X)
    if not isinstance(N, Integral) or N != len(X):
        raise ValueError("N must equal the number of feature rows")
    if not isinstance(column, Integral) or not 0 <= column < len(X[0]):
        raise ValueError("column must be a valid nonnegative feature index")
    return X


def calculate_mean(X, column, N):
    X = _validate_column(X, column, N)
    return _column_mean(X, column, N)


def _column_mean(X, column, N):
    total = 0
    for i in range(N):
        total += X[i][column]

    return total / N


def calculate_std(X, column, N, mean):
    X = _validate_column(X, column, N)
    _finite_number(mean, "mean")
    return _column_std(X, column, N, mean)


def _column_std(X, column, N, mean):
    total = 0

    for i in range(N):
        difference = X[i][column] - mean
        total += difference**2

    return (total / N) ** 0.5

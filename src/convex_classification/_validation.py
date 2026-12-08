"""Shared shape and finiteness checks for the NumPy objectives."""
import numpy as np


def training_data(X, y, lam):
    X = np.array(X, dtype=float, copy=True)
    y = np.array(y, copy=True)
    if X.ndim != 2 or min(X.shape, default=0) == 0:
        raise ValueError('X must be a nonempty two-dimensional matrix')
    if not np.all(np.isfinite(X)) or not np.all(X[:, -1] == 1):
        raise ValueError('X must be finite with a final bias column of ones')
    if y.shape != (len(X),) or not np.all(np.isfinite(y)):
        raise ValueError('y must contain one finite label per instance')
    if not np.isfinite(lam) or lam < 0:
        raise ValueError('lam must be finite and nonnegative')
    X.setflags(write=False)
    y.setflags(write=False)
    return X, y


def parameters(w, shape):
    w = np.asarray(w, dtype=float)
    if w.shape != shape or not np.all(np.isfinite(w)):
        raise ValueError(f'parameters must be finite with shape {shape}')
    return w


def features(X, n_features):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != n_features or not np.all(np.isfinite(X)):
        raise ValueError('prediction features have incompatible shape or nonfinite values')
    return X


def penalized(w):
    result = w.copy()
    result[-1] = 0
    return result

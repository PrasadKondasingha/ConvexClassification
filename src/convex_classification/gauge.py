"""Zero-class-sum projection and a deterministic orthonormal contrast basis."""
import numpy as np


def project_gauge(W):
    W = np.asarray(W, dtype=float)
    if W.ndim != 2 or W.shape[1] < 2:
        raise ValueError('gauge weights must be a matrix with at least two classes')
    return W - W.mean(axis=1, keepdims=True)


def class_basis(n_classes):
    """Helmert contrasts: Q.T @ Q = I and Q.T @ ones(K) = 0."""
    if not isinstance(n_classes, (int, np.integer)) or n_classes < 2:
        raise ValueError('n_classes must be an integer >= 2')
    Q = np.zeros((n_classes, n_classes-1))
    for j in range(n_classes-1):
        scale = np.sqrt((j+1)*(j+2))
        Q[:j+1, j] = 1/scale
        Q[j+1, j] = -(j+1)/scale
    return Q

"""Vectorized binary logistic regression with an unregularized final bias."""
import numpy as np

from ._validation import features, parameters, penalized, training_data


def sigmoid(u):
    """Stable sigmoid for scalar or array inputs, without probability clipping."""
    u = np.asarray(u, dtype=float)
    exp_negative_abs = np.exp(-np.abs(u))
    return np.where(u >= 0, 1 / (1 + exp_negative_abs), exp_negative_abs / (1 + exp_negative_abs))


def softplus(u):
    return np.logaddexp(0., u)


class BinaryLogistic:
    """Sum of binary log losses plus lam/2 times squared feature weights."""

    def __init__(self, X, y, lam=1.0):
        self.X, self.y = training_data(X, y, lam)
        if not np.all(np.isin(self.y, [0, 1])):
            raise ValueError('binary labels must be zero or one')
        self.lam = float(lam)
        self.shape = (self.X.shape[1],)
        # Float signs avoid unsigned-label underflow and are reused per iteration.
        self._loss_sign = np.where(self.y == 1, -1.0, 1.0)

    def project(self, w):
        return parameters(w, self.shape).copy()

    def value(self, w):
        w = parameters(w, self.shape)
        losses = softplus(self._loss_sign * (self.X @ w))
        return float(losses.sum() + 0.5*self.lam*np.sum(w[:-1]**2))

    def gradient(self, w):
        w = parameters(w, self.shape)
        u = self.X @ w
        # Retain tiny residuals for confident positive labels instead of p - 1.
        residual = self._loss_sign * sigmoid(self._loss_sign * u)
        return self.X.T @ residual + self.lam*penalized(w)

    def curvature(self, w):
        """Cache the score curvature once per outer Newton iteration."""
        u = self.X @ parameters(w, self.shape)
        # One exponential per score; preserve tiny curvature in both tails.
        tail = np.exp(-np.abs(u))
        weights = tail / (1 + tail)**2
        def matvec(v):
            v = parameters(v, self.shape)
            return self.X.T @ (weights*(self.X @ v)) + self.lam*penalized(v)
        return matvec

    def hvp(self, w, v):
        return self.curvature(w)(v)

    def probabilities(self, w, X=None):
        X = self.X if X is None else features(X, self.shape[0])
        return sigmoid(X @ parameters(w, self.shape))

    def predict(self, w, X=None):
        return (self.probabilities(w, X) >= 0.5).astype(int)

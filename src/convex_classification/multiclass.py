import numpy as np

from ._validation import features, parameters, penalized, training_data
from .gauge import class_basis, project_gauge


def log_softmax(scores):
    shifted = scores - np.max(scores, axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


class SoftmaxRegression:
    def __init__(self, X, y, lam=1.0):
        self.X, labels = training_data(X, y, lam)
        if np.any(labels != labels.astype(int)) or np.any(labels < 0):
            raise ValueError("class labels must be nonnegative integers")
        self.y = labels.astype(int)
        self.n_classes = int(self.y.max()) + 1
        if self.n_classes < 2 or not np.array_equal(
            np.unique(self.y), np.arange(self.n_classes)
        ):
            raise ValueError("labels must cover consecutive classes starting at zero")
        self.lam = float(lam)
        self.shape = (self.X.shape[1], self.n_classes)

    def project(self, W):
        return project_gauge(parameters(W, self.shape))

    def value(self, W):
        W = parameters(W, self.shape)
        log_p = log_softmax(self.X @ W)
        return float(
            -log_p[np.arange(len(self.y)), self.y].sum()
            + 0.5 * self.lam * np.sum(W[:-1] ** 2)
        )

    def gradient(self, W):
        W = parameters(W, self.shape)
        residual = self.probabilities(W)
        residual[np.arange(len(self.y)), self.y] -= 1
        return self.X.T @ residual + self.lam * penalized(W)

    def curvature(self, W):
        probabilities = self.probabilities(W)

        def matvec(V):
            V = parameters(V, self.shape)
            score_step = self.X @ V
            weighted_step = probabilities * (
                score_step - np.sum(probabilities * score_step, axis=1, keepdims=True)
            )
            return self.X.T @ weighted_step + self.lam * penalized(V)

        return matvec

    def hvp(self, W, V):
        return self.curvature(W)(V)

    def probabilities(self, W, X=None):
        X = self.X if X is None else features(X, self.shape[0])
        return np.exp(log_softmax(X @ parameters(W, self.shape)))

    def predict(self, W, X=None):
        return self.probabilities(W, X).argmax(axis=1)

    def reduced(self):
        return ReducedSoftmax(self)


class ReducedSoftmax:
    """Use W = U Q.T to remove the redundant class direction before CG."""

    def __init__(self, model):
        self.model = model
        self.Q = class_basis(model.n_classes)
        self.shape = (model.shape[0], model.n_classes - 1)

    def project(self, U):
        return parameters(U, self.shape).copy()

    def expand(self, U):
        return parameters(U, self.shape) @ self.Q.T

    def value(self, U):
        return self.model.value(self.expand(U))

    def gradient(self, U):
        return self.model.gradient(self.expand(U)) @ self.Q

    def curvature(self, U):
        full_matvec = self.model.curvature(self.expand(U))

        def matvec(T):
            return full_matvec(self.expand(T)) @ self.Q

        return matvec

    def hvp(self, U, T):
        return self.curvature(U)(T)

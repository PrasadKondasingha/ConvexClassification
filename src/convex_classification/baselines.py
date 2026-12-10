import numpy as np
from sklearn.linear_model import LogisticRegression

from .multiclass import SoftmaxRegression

BASELINES = ("saga", "newton-cg", "lbfgs")


def fit_baseline(data, solver, lam, *, tolerance=1e-10, max_iter=20000, seed=42):
    if solver not in BASELINES or not np.isfinite(lam) or lam <= 0:
        raise ValueError("baseline requires a supported solver and positive lam")
    estimator = LogisticRegression(
        solver=solver,
        C=1 / lam,  # Sum loss + lam/2 * ||w||²; the intercept is separate.
        fit_intercept=True,
        penalty="l2",
        tol=tolerance,
        max_iter=max_iter,
        random_state=seed,
    )
    return estimator.fit(data.X_train[:, :-1], data.y_train)


def sklearn_weights(estimator, model):
    if isinstance(model, SoftmaxRegression):
        return model.project(np.vstack([estimator.coef_.T, estimator.intercept_]))
    return np.concatenate([estimator.coef_[0], estimator.intercept_])

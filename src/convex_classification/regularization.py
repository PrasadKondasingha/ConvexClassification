from math import isfinite
from numbers import Real


def _validate(w, lam):
    if not isinstance(lam, Real) or not isfinite(lam) or lam < 0:
        raise ValueError("lam must be a finite nonnegative number")
    try:
        values = list(w)
    except TypeError as error:
        raise ValueError("weights must be a nonempty vector") from error
    if not values:
        raise ValueError("weights must include a final bias coordinate")
    for value in values:
        if not isinstance(value, Real) or not isfinite(value):
            raise ValueError("weights must contain only finite real numbers")
    return values


# The final coordinate is the bias and is not penalized.
def regularization(w, lam):
    w = _validate(w, lam)
    return 0.5 * lam * sum(x * x for x in w[:-1])


def regularization_gradient(w, lam):
    w = _validate(w, lam)
    return [lam * x for x in w[:-1]] + [0.0]


def regularization_hvp(v, lam):
    v = _validate(v, lam)
    return [lam * x for x in v[:-1]] + [0.0]

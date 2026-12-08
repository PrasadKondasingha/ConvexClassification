# Regularization
def regularization(w, lam):
    return 0.5 * lam * sum(x * x for x in w[:-1])


def regularization_gradient(w, lam):
    return [lam * x for x in w[:-1]] + [0.0]


def regularization_hvp(v, lam):
    return [lam * x for x in v[:-1]] + [0.0]

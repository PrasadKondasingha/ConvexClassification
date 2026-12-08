"""Optional instrumentation for pinned sklearn 1.6.1, separate from timed fits.

These scoped patches wrap, but never replace, sklearn's numerical algorithms.
They are process-global while active: use only in a single sequential experiment.
SAGA's compiled inner loop exposes no per-epoch parameters; no trace is invented.
"""
from contextlib import ExitStack, contextmanager
from time import perf_counter
from unittest.mock import patch

import numpy as np
import sklearn
from sklearn.linear_model import _logistic
from sklearn.utils import optimize as _optimize

from .multiclass import SoftmaxRegression


class BaselineTrace:
    def __init__(self, model):
        self.model = model
        self.counts = {'objective': 0, 'gradient': 0, 'hvp': 0}
        self.cg_iterations = 0
        self.records = []
        self.start = perf_counter()
        self.last_weights = None

    def decode(self, coef):
        if isinstance(self.model, SoftmaxRegression):
            return self.model.project(np.asarray(coef).reshape(self.model.shape[::-1], order='F').T)
        return np.asarray(coef)

    def record(self, weights, iteration):
        stamp = perf_counter()-self.start
        self.records.append({'iteration': iteration, 'objective': self.model.value(weights),
                                 'gradient_norm': float(np.linalg.norm(self.model.gradient(weights))),
                                 'elapsed_seconds': stamp, 'objective_evaluations': self.counts['objective'],
                                 'gradient_evaluations': self.counts['gradient'], 'hvp_evaluations': self.counts['hvp'],
                                 'total_cg_iterations': self.cg_iterations})
        self.last_weights = weights.copy()

    def finish(self, weights, iteration):
        if self.records and np.array_equal(weights, self.last_weights) and self.records[-1]['iteration'] == iteration:
            self.records.pop()
        self.record(weights, iteration)


@contextmanager
def baseline_telemetry(model, solver):
    if sklearn.__version__ != '1.6.1':
        raise RuntimeError('baseline tracing requires pinned scikit-learn==1.6.1; clean baseline fits use public APIs')
    if solver not in {'newton-cg', 'lbfgs'}:
        raise ValueError('continuous baseline histories are supported only for newton-cg and lbfgs')
    trace = BaselineTrace(model)
    with ExitStack() as stack:
        if solver == 'newton-cg':
            original_newton = _logistic._newton_cg
            original_cg = _optimize._cg
            def traced_newton(*, grad_hess, func, grad, x0, **kwargs):
                def objective(*args):
                    trace.counts['objective'] += 1
                    return func(*args)
                def gradient(*args):
                    trace.counts['gradient'] += 1
                    return grad(*args)
                def curvature(coef, *args):
                    trace.counts['gradient'] += 1
                    trace.record(trace.decode(coef), len(trace.records))
                    g, hess = grad_hess(coef, *args)
                    def matvec(v):
                        trace.counts['hvp'] += 1
                        return hess(v)
                    return g, matvec
                return original_newton(grad_hess=curvature, func=objective, grad=gradient, x0=x0, **kwargs)
            def traced_cg(fhess_p, fgrad, *args, **kwargs):
                updates = 0
                def observed(v):
                    nonlocal updates
                    Av = fhess_p(v)
                    curvature = float(v @ Av)
                    tiny = 16*np.finfo(np.float64).eps*float(v @ v)
                    # Match the installed _cg curvature branches without changing them.
                    if curvature > tiny or (curvature < 0 and updates == 0):
                        updates += 1
                    return Av
                result = original_cg(observed, fgrad, *args, **kwargs)
                trace.cg_iterations += updates
                return result
            stack.enter_context(patch.object(_logistic, '_newton_cg', traced_newton))
            stack.enter_context(patch.object(_optimize, '_cg', traced_cg))
        else:
            original_minimize = _logistic.optimize.minimize
            def traced_minimize(fun, x0, *args, **kwargs):
                trace.record(trace.decode(x0), 0)
                previous_callback = kwargs.get('callback')
                def objective(*call_args):
                    trace.counts['objective'] += 1
                    trace.counts['gradient'] += 1
                    return fun(*call_args)
                def callback(xk):
                    trace.record(trace.decode(xk), len(trace.records))
                    if previous_callback is not None:
                        previous_callback(xk)
                kwargs['callback'] = callback
                return original_minimize(objective, x0, *args, **kwargs)
            stack.enter_context(patch.object(_logistic.optimize, 'minimize', traced_minimize))
        yield trace

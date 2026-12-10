import numpy as np
import pytest

from convex_classification.binary_logistic import BinaryLogistic
from convex_classification.multiclass import SoftmaxRegression
from convex_classification.optim import (
    SolverOptions,
    armijo,
    conjugate_gradient,
    newton_cg,
)


def test_cg_solves_known_spd_system_and_counts_every_call():
    A = np.array([[4.0, 1], [1, 3.0]])
    b = np.array([1.0, 2.0])
    calls = []

    def matvec(v):
        calls.append(1)
        return A @ v

    result = conjugate_gradient(matvec, b, rtol=1e-12, max_iter=10)
    assert result.status == "converged"
    np.testing.assert_allclose(A @ result.direction, b, atol=1e-12)
    assert result.matvecs == len(calls) == result.iterations
    zero = conjugate_gradient(matvec, np.zeros(2))
    assert zero.iterations == zero.matvecs == 0


def test_cg_reports_curvature_and_iteration_limits():
    result = conjugate_gradient(lambda v: -v, np.ones(2))
    assert result.status == "nonpositive_curvature"
    result = conjugate_gradient(
        lambda v: np.array([1.0, 3.0]) * v, np.ones(2), max_iter=1, rtol=1e-14
    )
    assert result.status == "iteration_limit"


def test_armijo_rejects_ascent_and_handles_exhaustion():
    def value(w):
        return float(w @ w / 2)

    with pytest.raises(ValueError):
        armijo(value, np.ones(1), 0.5, np.ones(1), np.ones(1))
    search = armijo(
        value, np.ones(1), 0.5, np.ones(1), np.array([-10.0]), max_backtracks=0
    )
    assert not search.accepted


@pytest.mark.parametrize("multiclass", [False, True])
def test_newton_converges_with_armijo_and_preserves_initial_weights(multiclass):
    rng = np.random.default_rng(2)
    X = np.column_stack([rng.normal(size=(60, 4)), np.ones(60)])
    y = np.arange(60) % (3 if multiclass else 2)
    model = (
        SoftmaxRegression(X, y, 0.4).reduced()
        if multiclass
        else BinaryLogistic(X, y, 0.4)
    )
    initial = np.zeros(model.shape)
    result = newton_cg(
        model, initial, SolverOptions(gradient_atol=1e-7, gradient_rtol=0)
    )
    assert result.converged
    assert result.gradient_norm < 1e-7
    np.testing.assert_array_equal(initial, 0)
    assert len(result.history) == result.iterations + 1
    assert result.counts.hvp >= result.cg_iterations
    assert result.counts.gradient == result.iterations + 1
    assert result.counts.objective >= result.iterations + 1
    for before, after in zip(result.history[:-1], result.history[1:], strict=True):
        assert (
            after.objective
            <= before.objective + 1e-4 * after.step_size * after.slope + 1e-12
        )


def test_zero_gradient_and_exhausted_outer_loop_have_distinct_statuses():
    model = BinaryLogistic([[-1, 1], [1, 1]], [0, 1], 0.1)
    result = newton_cg(model, options=SolverOptions(max_outer=0))
    assert result.status == "iteration_limit" and not result.converged
    stationary = BinaryLogistic([[0, 1], [0, 1]], [0, 1], 0.1)
    result = newton_cg(stationary)
    assert result.converged and result.cg_iterations == 0


def test_failed_search_reports_attempted_evaluations_in_final_history():
    class InconsistentQuadratic:
        shape = (1,)
        project = staticmethod(lambda w: np.array(w, copy=True))
        value = staticmethod(lambda w: float(w @ w / 2))
        gradient = staticmethod(lambda w: -w.copy())
        curvature = staticmethod(lambda w: lambda v: v.copy())

    result = newton_cg(
        InconsistentQuadratic(), np.ones(1), SolverOptions(max_backtracks=0)
    )
    assert result.status == "line_search_failed"
    assert result.iterations == 0
    assert result.history[-1].objective_evaluations == result.counts.objective == 2
    assert result.history[-1].hvp_evaluations == result.counts.hvp == 1
    assert result.history[-1].total_cg_iterations == result.cg_iterations


def test_bad_curvature_uses_recorded_steepest_descent_safeguard():
    class QuadraticWithBadCurvature:
        shape = (1,)
        project = staticmethod(lambda w: np.array(w, copy=True))
        value = staticmethod(lambda w: float(w @ w / 2))
        gradient = staticmethod(lambda w: w.copy())
        curvature = staticmethod(lambda w: lambda v: -v.copy())

    result = newton_cg(QuadraticWithBadCurvature(), np.ones(1))
    assert result.converged
    assert result.history[-1].safeguard == "steepest_descent"
    assert result.counts.hvp == 1 and result.cg_iterations == 0


def test_cg_rejects_incompatible_operator_shapes():
    with pytest.raises(ValueError, match="shape"):
        conjugate_gradient(lambda v: np.ones((2, 2)), np.ones(2))

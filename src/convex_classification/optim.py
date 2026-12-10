from dataclasses import dataclass, field, replace
from time import perf_counter

import numpy as np


def inner(a, b):
    return float(np.sum(a * b))


@dataclass(frozen=True)
class CGResult:
    direction: np.ndarray
    iterations: int
    matvecs: int
    residual_norm: float
    status: str


def conjugate_gradient(matvec, rhs, *, rtol=1e-3, atol=0.0, max_iter=200):
    """Solve A d = rhs from zero; A must be SPD on the active subspace."""
    rhs = np.asarray(rhs, dtype=float)
    if not np.all(np.isfinite(rhs)) or rtol < 0 or atol < 0 or max_iter < 0:
        raise ValueError("CG requires finite rhs and nonnegative limits/tolerances")
    d = np.zeros_like(rhs)
    r = rhs.copy()
    p = r.copy()
    squared = inner(r, r)
    threshold = max(atol, rtol * np.sqrt(squared))
    calls = 0
    for iteration in range(max_iter + 1):
        norm = float(np.sqrt(squared))
        if norm <= threshold:
            return CGResult(d, iteration, calls, norm, "converged")
        if iteration == max_iter:
            return CGResult(d, iteration, calls, norm, "iteration_limit")
        if not np.all(np.isfinite(p)):
            return CGResult(d, iteration, calls, norm, "nonfinite")
        Ap = np.asarray(matvec(p), dtype=float)
        calls += 1
        if Ap.shape != rhs.shape:
            raise ValueError("operator output shape must match rhs shape")
        curvature = inner(p, Ap)
        if not np.isfinite(curvature) or curvature <= 0:
            return CGResult(d, iteration, calls, norm, "nonpositive_curvature")
        alpha = squared / curvature
        d = d + alpha * p
        r = r - alpha * Ap
        next_squared = inner(r, r)
        if not np.isfinite(next_squared) or not np.all(np.isfinite(d)):
            return CGResult(
                np.zeros_like(rhs), iteration + 1, calls, float("inf"), "nonfinite"
            )
        p = r + (next_squared / squared) * p
        squared = next_squared


@dataclass(frozen=True)
class LineSearchResult:
    accepted: bool
    step_size: float
    objective: float
    backtracks: int


def armijo(
    value, w, objective, gradient, direction, *, c=1e-4, rho=0.5, max_backtracks=40
):
    slope = inner(gradient, direction)
    if not np.isfinite(slope) or slope >= 0:
        raise ValueError("Armijo requires a finite descent direction")
    if not 0 < c < 1 or not 0 < rho < 1 or max_backtracks < 0:
        raise ValueError("invalid backtracking parameters")
    step = 1.0
    for backtracks in range(max_backtracks + 1):
        trial_w = w + step * direction
        trial = value(trial_w) if np.all(np.isfinite(trial_w)) else float("inf")
        if np.isfinite(trial) and trial <= objective + c * step * slope:
            return LineSearchResult(True, step, trial, backtracks)
        step *= rho
    return LineSearchResult(False, 0.0, objective, max_backtracks)


@dataclass(frozen=True)
class SolverOptions:
    max_outer: int = 100
    max_cg: int = 200
    gradient_atol: float = 1e-6
    gradient_rtol: float = 0.0
    cg_rtol: float = 1e-2
    cg_atol: float = 0.0
    damping: float = 1e-10
    armijo_c: float = 1e-4
    backtrack_rho: float = 0.5
    max_backtracks: int = 40

    def __post_init__(self):
        if min(self.max_outer, self.max_cg, self.max_backtracks) < 0:
            raise ValueError("iteration limits must be nonnegative")
        tolerances = [
            self.gradient_atol,
            self.gradient_rtol,
            self.cg_rtol,
            self.cg_atol,
            self.damping,
        ]
        if not np.all(np.isfinite(tolerances)) or min(tolerances) < 0:
            raise ValueError("tolerances and damping must be finite and nonnegative")
        if (
            not 0 < self.cg_rtol < 1
            or not 0 < self.armijo_c < 1
            or not 0 < self.backtrack_rho < 1
        ):
            raise ValueError(
                "relative CG tolerance and line-search constants must lie in (0,1)"
            )


@dataclass
class EvaluationCounts:
    objective: int = 0
    gradient: int = 0
    hvp: int = 0


@dataclass(frozen=True)
class Iteration:
    iteration: int
    objective: float
    gradient_norm: float
    elapsed_seconds: float
    objective_evaluations: int
    gradient_evaluations: int
    hvp_evaluations: int
    total_cg_iterations: int
    cg_iterations: int = 0
    cg_residual: float = 0.0
    cg_status: str = "initial"
    step_size: float = 0.0
    slope: float = 0.0
    backtracks: int = 0
    safeguard: str = ""


@dataclass(frozen=True)
class NewtonResult:
    weights: np.ndarray
    objective: float
    gradient_norm: float
    iterations: int
    cg_iterations: int
    counts: EvaluationCounts
    status: str
    elapsed_seconds: float
    history: list[Iteration] = field(default_factory=list)

    @property
    def converged(self):
        return self.status == "converged"


class _Evaluations:
    def __init__(self, model):
        self.model = model
        self.counts = EvaluationCounts()

    def value(self, w):
        self.counts.objective += 1
        return self.model.value(w)

    def gradient(self, w):
        self.counts.gradient += 1
        return self.model.gradient(w)

    def curvature(self, w, damping):
        matvec = self.model.curvature(w)

        def counted(v):
            self.counts.hvp += 1
            return matvec(v) + damping * v

        return counted


def newton_cg(model, initial=None, options=None):
    """Stop at ||g|| <= max(atol, rtol*||g_initial||).

    Damping applies only to CG; Armijo tests the original objective.
    Invalid curvature or a non-descent step falls back to -gradient.
    """
    options = options or SolverOptions()
    start = perf_counter()
    w = model.project(np.zeros(model.shape) if initial is None else initial)
    evaluated = _Evaluations(model)
    value = evaluated.value(w)
    gradient = evaluated.gradient(w)
    threshold = max(
        options.gradient_atol, options.gradient_rtol * np.linalg.norm(gradient)
    )
    history = []
    total_cg = 0
    details = {}
    status = "iteration_limit"
    for iteration in range(options.max_outer + 1):
        norm = float(np.linalg.norm(gradient))
        counts = evaluated.counts
        history.append(
            Iteration(
                iteration,
                value,
                norm,
                perf_counter() - start,
                counts.objective,
                counts.gradient,
                counts.hvp,
                total_cg,
                **details,
            )
        )
        if not np.isfinite(value) or not np.isfinite(norm):
            status = "nonfinite"
            break
        if norm <= threshold:
            status = "converged"
            break
        if iteration == options.max_outer:
            break
        cg = conjugate_gradient(
            evaluated.curvature(w, options.damping),
            -gradient,
            rtol=min(options.cg_rtol, np.sqrt(norm)),
            atol=options.cg_atol,
            max_iter=options.max_cg,
        )
        total_cg += cg.iterations
        direction = model.project(cg.direction)
        safeguard = ""
        slope = inner(gradient, direction)
        if (
            cg.status in {"nonpositive_curvature", "nonfinite"}
            or not np.isfinite(slope)
            or slope >= 0
        ):
            direction = -gradient
            slope = -inner(gradient, gradient)
            safeguard = "steepest_descent"
        search = armijo(
            evaluated.value,
            w,
            value,
            gradient,
            direction,
            c=options.armijo_c,
            rho=options.backtrack_rho,
            max_backtracks=options.max_backtracks,
        )
        if not search.accepted:
            status = "line_search_failed"
            history[-1] = replace(
                history[-1],
                elapsed_seconds=perf_counter() - start,
                objective_evaluations=evaluated.counts.objective,
                hvp_evaluations=evaluated.counts.hvp,
                total_cg_iterations=total_cg,
                cg_iterations=cg.iterations,
                cg_residual=cg.residual_norm,
                cg_status=cg.status,
                slope=slope,
                backtracks=search.backtracks,
                safeguard=safeguard,
            )
            break
        w = model.project(w + search.step_size * direction)
        value = search.objective
        gradient = evaluated.gradient(w)
        details = {
            "cg_iterations": cg.iterations,
            "cg_residual": cg.residual_norm,
            "cg_status": cg.status,
            "step_size": search.step_size,
            "slope": slope,
            "backtracks": search.backtracks,
            "safeguard": safeguard,
        }
    return NewtonResult(
        w.copy(),
        value,
        norm,
        iteration,
        total_cg,
        evaluated.counts,
        status,
        perf_counter() - start,
        history,
    )

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import warnings
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_info, threadpool_limits

from .baselines import BASELINES, fit_baseline, sklearn_weights
from .binary_logistic import BinaryLogistic, softplus
from .data import TASKS, prepare_task
from .multiclass import SoftmaxRegression, log_softmax
from .optim import SolverOptions, newton_cg
from .telemetry import baseline_telemetry

METHODS = ("custom-newton-cg", *BASELINES)


def _save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def evaluate(model, weights, X, y):
    scores = X @ weights
    if isinstance(model, BinaryLogistic):
        loss = softplus((1 - 2 * y) * scores).mean()
        predictions = (scores >= 0).astype(int)
    else:
        loss = -log_softmax(scores)[np.arange(len(y)), y].mean()
        predictions = scores.argmax(axis=1)
    return {"log_loss": float(loss), "accuracy": float(np.mean(predictions == y))}


def _custom_fit(model, options):
    objective = model.reduced() if isinstance(model, SoftmaxRegression) else model
    result = newton_cg(objective, options=options)
    weights = result.weights
    if isinstance(model, SoftmaxRegression):
        weights = objective.expand(weights)
    work = {
        "cg_iterations": result.cg_iterations,
        "hvp_evaluations": result.counts.hvp,
        "objective_evaluations": result.counts.objective,
        "gradient_evaluations": result.counts.gradient,
    }
    return weights, result, work


def _baseline_fit(data, method, config):
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        start = perf_counter()
        estimator = fit_baseline(
            data,
            method,
            config["lam"],
            tolerance=config["baseline_tolerance"],
            max_iter=config["baseline_max_iter"],
            seed=config["seed"],
        )
        elapsed = perf_counter() - start
    messages = [str(item.message) for item in captured]
    converged = not any(
        issubclass(item.category, ConvergenceWarning) for item in captured
    )
    return estimator, elapsed, converged, messages


def _baseline_trace(data, model, method, config):
    if method == "saga":
        return [], {
            "cg_iterations": 0,
            "hvp_evaluations": 0,
            "objective_evaluations": None,
            "gradient_evaluations": None,
        }
    with baseline_telemetry(model, method) as trace:
        estimator, _, _, _ = _baseline_fit(data, method, config)
    trace.finish(sklearn_weights(estimator, model), int(estimator.n_iter_[0]))
    return trace.records, {
        "cg_iterations": trace.cg_iterations,
        "hvp_evaluations": trace.counts["hvp"],
        "objective_evaluations": trace.counts["objective"],
        "gradient_evaluations": trace.counts["gradient"],
    }


def _validate_config(config):
    required = {
        "tasks",
        "methods",
        "lam",
        "seed",
        "repeats",
        "warmups",
        "test_fraction",
        "validation_fraction",
        "solver",
        "baseline_tolerance",
        "baseline_max_iter",
    }
    if set(config) != required:
        raise ValueError(f"config keys must be {sorted(required)}")
    if not config["tasks"] or not set(config["tasks"]) <= set(TASKS):
        raise ValueError("select at least one supported task")
    if not config["methods"] or not set(config["methods"]) <= set(METHODS):
        raise ValueError("select at least one supported method")
    if (
        config["repeats"] < 1
        or config["warmups"] < 0
        or config["lam"] <= 0
        or not np.isfinite(config["lam"])
    ):
        raise ValueError("positive lam/repeats and nonnegative warmups are required")
    if config["baseline_tolerance"] <= 0 or config["baseline_max_iter"] < 1:
        raise ValueError("baseline tolerance and iteration limit must be positive")
    return SolverOptions(**config["solver"])


def _metadata(config):
    package = Path(__file__).parent
    return {
        "created_utc": datetime.now(UTC).isoformat(),
        "config": config,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.machine(),
        "versions": {
            p: importlib.metadata.version(p)
            for p in ["numpy", "scipy", "scikit-learn", "matplotlib", "threadpoolctl"]
        },
        "threadpools": threadpool_info(),
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(package.glob("*.py"))
        },
        "objective": "sum log loss + lam/2 * squared feature norm; bias excluded",
        "sklearn_conversion": "C = 1 / lam (no sample or class weights)",
        "timing": "one thread; clean baseline fits; custom fit includes native history; preprocessing/evaluation/plotting excluded",
        "histories": "first measured custom run; separate deterministic instrumented sklearn runs, with diagnostic overhead",
        "limits": [
            "SAGA internal loss/gradient counts and continuous history are unavailable; CG/HVP are zero.",
            "Baseline work counts are from a separate fit with the same data, seed, settings and zero initialization.",
            "Fixed lam is prespecified, not tuned on validation or test data.",
        ],
    }


def _write_summary(output, runs):
    summary = []
    for task in dict.fromkeys(r["task"] for r in runs):
        for method in dict.fromkeys(r["method"] for r in runs if r["task"] == task):
            group = [r for r in runs if r["task"] == task and r["method"] == method]
            row = {
                "task": task,
                "method": method,
                "repeats": len(group),
                "median_fit_seconds": median(r["fit_seconds"] for r in group),
                "all_converged": all(r["converged"] for r in group),
            }
            for key in [
                "objective",
                "gradient_norm",
                "test_log_loss",
                "test_accuracy",
                "iterations",
                "cg_iterations",
                "hvp_evaluations",
                "objective_evaluations",
                "gradient_evaluations",
            ]:
                values = [r[key] for r in group]
                row[key] = (
                    median(values) if all(v is not None for v in values) else None
                )
            summary.append(row)
    with (output / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    lines = [
        "# Part A experiment results",
        "",
        "Median measurements across recorded repeats. Objectives use summed training losses with the bias excluded from regularization.",
        "",
        "| Task | Method | Objective | Gradient norm | Fit (s) | Test accuracy | Test log loss | Iterations/epochs | CG | HVP | Converged |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in summary:
        lines.append(
            f"| {r['task']} | {r['method']} | {r['objective']:.8f} | {r['gradient_norm']:.3g} | {r['median_fit_seconds']:.5f} | {r['test_accuracy']:.3%} | {r['test_log_loss']:.5f} | {r['iterations']:g} | {r['cg_iterations']:g} | {r['hvp_evaluations']:g} | {r['all_converged']} |"
        )
    lines += [
        "",
        "Iteration counts are Newton/L-BFGS iterations or SAGA epochs, so they are not directly comparable.",
        "Converged means the custom gradient criterion was met or sklearn emitted no ConvergenceWarning; final gradient norms give a common independent check.",
        "Baseline CG/HVP and evaluation counts come from separate instrumented fits, not timed fits. SAGA has zero CG/HVP; its internal objective/gradient counts and trajectory are unavailable.",
        "Convergence figures use continuous instrumented Newton/L-BFGS histories and custom native histories. SAGA is shown only as a final measured point. Trace timings include diagnostic overhead and differ from clean median fit times.",
        "",
        "Raw per-fit measurements and weights are in `raw/`; histories and figures are in `histories/` and `figures/`. Configuration, splits, source fingerprints and environment are recorded in `metadata.json`.",
    ]
    (output / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    return summary


def run_experiments(config, output, *, plots=True):
    options = _validate_config(config)
    output = Path(output)
    for folder in ["raw", "histories", "figures"]:
        (output / folder).mkdir(parents=True, exist_ok=True)
    runs = []
    with threadpool_limits(limits=1):
        metadata = _metadata(config)
        metadata["datasets"] = []
        for task in config["tasks"]:
            data = prepare_task(
                task,
                seed=config["seed"],
                test_fraction=config["test_fraction"],
                validation_fraction=config["validation_fraction"],
            )
            model = data.objective(config["lam"])
            metadata["datasets"].append(data.metadata())
            for method in config["methods"]:
                baseline_history, baseline_work = [], {}
                if method != "custom-newton-cg":
                    baseline_history, baseline_work = _baseline_trace(
                        data, model, method, config
                    )
                for repetition in range(-config["warmups"], config["repeats"]):
                    if method == "custom-newton-cg":
                        weights, result, work = _custom_fit(model, options)
                        elapsed = result.elapsed_seconds
                        iterations = result.iterations
                        converged = result.converged
                        status = result.status
                        history = [asdict(item) for item in result.history]
                        messages = []
                    else:
                        estimator, elapsed, converged, messages = _baseline_fit(
                            data, method, config
                        )
                        weights = sklearn_weights(estimator, model)
                        iterations = int(estimator.n_iter_[0])
                        work = baseline_work
                        history = baseline_history
                        status = "completed" if converged else "convergence_warning"
                    if repetition < 0:
                        continue
                    row = dict(
                        task=task,
                        method=method,
                        repetition=repetition,
                        fit_seconds=elapsed,
                        iterations=iterations,
                        iteration_unit="epochs"
                        if method == "saga"
                        else "outer_iterations",
                        objective=model.value(weights),
                        gradient_norm=float(np.linalg.norm(model.gradient(weights))),
                        converged=converged,
                        status=status,
                        warnings=messages,
                        work_counts_source="timed_fit"
                        if method == "custom-newton-cg"
                        else "separate_deterministic_fit",
                        **work,
                    )
                    for split in ["validation", "test"]:
                        metrics = evaluate(
                            model,
                            weights,
                            getattr(data, "X_" + split),
                            getattr(data, "y_" + split),
                        )
                        row.update({split + "_" + k: v for k, v in metrics.items()})
                    runs.append(row)
                    np.savez_compressed(
                        output / "raw" / f"{task}_{method}_{repetition}.npz",
                        weights=weights,
                    )
                    if repetition == 0:
                        _save_json(
                            output / "histories" / f"{task}_{method}.json", history
                        )
                print(
                    f"{task:18s} {method:17s} objective={row['objective']:.8f} |g|={row['gradient_norm']:.3g} {status}",
                    flush=True,
                )
        _save_json(output / "raw/runs.json", runs)
        _save_json(output / "metadata.json", metadata)
        summary = _write_summary(output, runs)
        if plots:
            from .plotting import make_plots

            make_plots(output)
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Run Part A classification experiments."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/part_a.json"))
    parser.add_argument("--output", type=Path, default=Path("results/part_a"))
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    run_experiments(
        json.loads(args.config.read_text()), args.output, plots=not args.no_plots
    )


if __name__ == "__main__":
    main()

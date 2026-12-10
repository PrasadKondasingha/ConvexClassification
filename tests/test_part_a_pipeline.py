import numpy as np
import pytest
from sklearn._loss.loss import HalfBinomialLoss, HalfMultinomialLoss
from sklearn.datasets import load_wine
from sklearn.linear_model._linear_loss import LinearModelLoss

from convex_classification.baselines import fit_baseline, sklearn_weights
from convex_classification.data import prepare_task
from convex_classification.multiclass import SoftmaxRegression
from convex_classification.optim import SolverOptions, newton_cg


def test_preprocessing_uses_only_training_statistics_and_is_reproducible():
    a = prepare_task("wine", seed=12)
    b = prepare_task("wine", seed=12)
    np.testing.assert_array_equal(a.train_indices, b.train_indices)
    np.testing.assert_array_equal(a.X_train[:, -1], 1)
    np.testing.assert_allclose(a.X_train[:, :-1].mean(axis=0), 0, atol=1e-14)
    raw = load_wine().data
    np.testing.assert_allclose(a.means, raw[a.train_indices].mean(axis=0))
    np.testing.assert_allclose(
        a.X_test[:, :-1], (raw[a.test_indices] - a.means) / a.stds
    )
    assert not set(a.train_indices) & set(a.test_indices)
    assert not set(a.train_indices) & set(a.validation_indices)


@pytest.mark.parametrize("task", ["breast_cancer", "wine"])
def test_sklearn_normalization_matches_objective_at_arbitrary_weights(task):
    data = prepare_task(task)
    model = data.objective(0.7)
    rng = np.random.default_rng(11)
    W = model.project(rng.normal(size=model.shape) * 0.1)
    multiclass = isinstance(model, SoftmaxRegression)
    loss = LinearModelLoss(
        HalfMultinomialLoss(n_classes=data.n_classes)
        if multiclass
        else HalfBinomialLoss(),
        fit_intercept=True,
    )
    coef = W.T.ravel(order="F") if multiclass else W
    expected_value, expected_gradient = loss.loss_gradient(
        coef,
        data.X_train[:, :-1],
        data.y_train.astype(float),
        l2_reg_strength=0.7 / len(data.y_train),
    )
    G = model.gradient(W)
    actual_gradient = G.T.ravel(order="F") if multiclass else G
    assert expected_value * len(data.y_train) == pytest.approx(
        model.value(W), abs=1e-10
    )
    np.testing.assert_allclose(
        expected_gradient * len(data.y_train), actual_gradient, atol=1e-11
    )


@pytest.mark.parametrize("task", ["digits_binary", "wine"])
def test_custom_solution_matches_independent_sklearn_solver(task):
    data = prepare_task(task)
    model = data.objective(1.0)
    optimized = model.reduced() if isinstance(model, SoftmaxRegression) else model
    result = newton_cg(optimized, options=SolverOptions(gradient_atol=1e-7))
    assert result.converged
    W = (
        optimized.expand(result.weights)
        if isinstance(model, SoftmaxRegression)
        else result.weights
    )
    baseline = fit_baseline(data, "newton-cg", 1.0, tolerance=1e-12)
    BW = sklearn_weights(baseline, model)
    assert model.value(W) == pytest.approx(model.value(BW), abs=1e-7)
    np.testing.assert_allclose(
        model.probabilities(W, data.X_test),
        baseline.predict_proba(data.X_test[:, :-1])[:, 1]
        if data.n_classes == 2
        else baseline.predict_proba(data.X_test[:, :-1]),
        atol=1e-6,
    )


@pytest.mark.parametrize("solver", ["newton-cg", "lbfgs"])
def test_baseline_telemetry_preserves_solution_and_records_real_work(solver):
    from convex_classification.telemetry import baseline_telemetry

    data = prepare_task("wine")
    model = data.objective(1.0)
    plain = fit_baseline(data, solver, 1.0)
    with baseline_telemetry(model, solver) as trace:
        traced = fit_baseline(data, solver, 1.0)
    trace.finish(sklearn_weights(traced, model), int(traced.n_iter_[0]))
    np.testing.assert_allclose(
        sklearn_weights(plain, model), sklearn_weights(traced, model), atol=1e-12
    )
    assert trace.records[0]["iteration"] == 0
    assert trace.records[-1]["objective"] == pytest.approx(
        model.value(sklearn_weights(traced, model))
    )
    assert trace.counts["objective"] > 0 and trace.counts["gradient"] > 0
    assert (trace.counts["hvp"] > 0) == (solver == "newton-cg")
    assert trace.cg_iterations <= trace.counts["hvp"]


def test_small_experiment_writes_reproducible_outputs(tmp_path):
    import json

    from convex_classification.experiments import run_experiments

    config = dict(
        tasks=["wine"],
        methods=["custom-newton-cg", "newton-cg"],
        lam=1.0,
        seed=42,
        repeats=1,
        warmups=0,
        test_fraction=0.2,
        validation_fraction=0.2,
        solver=dict(gradient_atol=1e-6),
        baseline_tolerance=1e-10,
        baseline_max_iter=20000,
    )
    summary = run_experiments(config, tmp_path, plots=False)
    assert len(summary) == 2
    assert (tmp_path / "summary.csv").exists()
    assert (tmp_path / "metadata.json").exists()
    assert len(list((tmp_path / "raw").glob("*.npz"))) == 2
    records = json.loads((tmp_path / "raw/runs.json").read_text())
    assert all(row["test_log_loss"] > 0 for row in records)
    assert all(row["gradient_norm"] < 1e-4 for row in records)

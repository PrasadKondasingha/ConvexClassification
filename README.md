# Convex Classification Beyond Softmax

Part A implements binary logistic regression and multiclass softmax regression with a custom Newton–conjugate-gradient (Newton–CG) optimizer, Hessian–vector products, and Armijo backtracking. It includes numerical verification and comparisons with scikit-learn SAGA, Newton–CG, and L-BFGS on Digits, Breast Cancer, and Wine.

Part B, covering nonstandard activations, is pending. The [project report](report/report.pdf) contains the completed Part A analysis and red placeholders for Part B.

## Setup and verification

Use Python 3.13. Create a virtual environment, then install the locked dependencies and editable package from the repository root:

```sh
python3.13 -m venv .venv
make setup
make check
```

`make format` formats all Python source, tests, and report tools with Ruff. `make lint-fix` applies safe lint fixes and formats the files. `make check` checks formatting, lint, spelling, and tests without rewriting files. Run individual checks with `make format-check`, `make lint`, `make spellcheck`, or `make test`. To use another environment, pass its interpreter as `make check PYTHON=/path/to/python`.

Ruff checks imports, unused code, common errors, and Python compatibility. Codespell checks source, Markdown, LaTeX, configuration, filenames, and saved text results. Virtual environments, caches, generated report inputs, build outputs, and binary files are excluded. The spelling exception for `\Alph` preserves the LaTeX command for uppercase alphabetic numbering.

To reproduce the benchmark and its plots:

```sh
.venv/bin/python -m convex_classification.experiments --config configs/part_a.json --output results/part_a
```

The suite covers objective and derivative calculations, numerical stability, regularization, preprocessing, optimizer behavior, dataset splits, and agreement with scikit-learn. The datasets used by the experiment code are bundled with scikit-learn.

## Implemented methods

- Stable sigmoid, signed-softplus binary loss, and shifted multiclass log-softmax.
- Summed empirical losses with a quadratic feature-weight penalty; the final bias coordinate is excluded from the penalty, gradient, and Hessian–vector product.
- Matrix-free conjugate gradients with residual stopping, an iteration cap, curvature checks, and a zero-residual exit.
- Newton iterations with gradient stopping, optional damping, Armijo backtracking, and a steepest-descent fallback.
- Softmax gauge removal through orthonormal Helmert contrasts, using `W = U Q.T` and `P × (K−1)` optimization parameters.
- Stratified training, validation, and test partitions, training-only standardization, and constant-feature handling.
- Baseline comparisons with separate instrumentation for computational work and convergence analysis.

## Model usage

Supply a feature matrix with a final column of ones for the bias. Binary labels must be zero or one.

```python
import numpy as np

from convex_classification.binary_logistic import BinaryLogistic
from convex_classification.multiclass import SoftmaxRegression
from convex_classification.optim import newton_cg

X = np.array([[-1.0, 1.0], [1.0, 1.0]])
binary = BinaryLogistic(X, [0, 1], lam=1.0)
result = newton_cg(binary)
print(result.status, result.gradient_norm, binary.predict(result.weights))

X3 = np.array([[-1.0, 1.0], [0.0, 1.0], [1.0, 1.0]])
softmax = SoftmaxRegression(X3, [0, 1, 2], lam=1.0)
reduced = softmax.reduced()
result = newton_cg(reduced)
W = reduced.expand(result.weights)
print(result.status, W.sum(axis=1), softmax.probabilities(W))
```

`BinaryLogistic.value`, `.gradient`, and `.hvp` evaluate the objective and its derivatives. Use `.probabilities` and `.predict` for prediction. Optimize softmax through `.reduced()` to remove the common-score gauge.

## Repository contents

| Path | Purpose |
|---|---|
| [report/report.pdf](report/report.pdf) | Project report: Part A derivations, measurements, and figures; Part B placeholders |
| [cot5615fa26_project_desiderata.pdf](cot5615fa26_project_desiderata.pdf) | Course project specification |
| [pyproject.toml](pyproject.toml) | Package metadata, dependencies, and command entry points |
| [src/convex_classification/binary_logistic.py](src/convex_classification/binary_logistic.py) | Binary objective, derivatives, and predictions |
| [src/convex_classification/multiclass.py](src/convex_classification/multiclass.py) | Full and reduced-coordinate softmax models |
| [src/convex_classification/optim.py](src/convex_classification/optim.py) | Conjugate gradients, Newton steps, and Armijo search |
| [src/convex_classification/data.py](src/convex_classification/data.py) | Dataset loading, splitting, and model construction |
| [src/convex_classification/preprocessing.py](src/convex_classification/preprocessing.py) | Feature standardization and bias augmentation |
| [src/convex_classification/baselines.py](src/convex_classification/baselines.py) | Scikit-learn baseline fitting and parameter conversion |
| [src/convex_classification/telemetry.py](src/convex_classification/telemetry.py) | Instrumentation for scikit-learn baselines |
| [src/convex_classification/experiments.py](src/convex_classification/experiments.py) | Experiment orchestration and measurement |
| [src/convex_classification/plotting.py](src/convex_classification/plotting.py) | Convergence and comparison plotting |
| [configs/smoke.json](configs/smoke.json) | Small Digits binary and Wine experiment configuration |
| [configs/part_a.json](configs/part_a.json) | Four-task configuration with five measured fits and one warm-up per method/task |
| [tests/](tests/) | Numerical, utility, optimizer, and integration tests |

## Comparison conventions and limits

The objective is **sum loss + `(lambda/2)` feature-weight penalty**. Equivalent unweighted scikit-learn fits use **`C = 1/lambda`**. Scikit-learn fits the intercept separately and receives features without the appended bias column.

The Part A configuration fixes `lambda=1`, uses seed 42, and specifies training/validation/test proportions of 60%/20%/20%. It does not perform hyperparameter selection. Validation and test metrics are evaluated separately.

SAGA iterations are epochs; Newton and L-BFGS iterations measure outer updates. Native stopping rules differ, so final gradient norms are recomputed using the same project routines. Baseline timing excludes the separate instrumentation fit. Instrumented time traces include diagnostic overhead. SAGA exposes only final convergence points, rather than continuous per-epoch trajectories.

The [project report](report/report.pdf) explains the mathematical derivations, measured comparisons, and experimental limitations.

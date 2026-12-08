# Convex Classification Beyond Softmax — Part A

Part A implements binary logistic regression and multiclass softmax regression using a custom Newton–CG optimizer, Hessian–vector products, and Armijo backtracking. It includes numerical verification and comparisons with scikit-learn SAGA, Newton–CG, and L-BFGS on Digits, Breast Cancer, and Wine.

## Setup and execution

Use Python 3.13 for the recorded environment. Create a virtual environment, install the pinned dependencies, and install this package:

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pip install --no-build-isolation --no-deps -e .
.venv/bin/python -m pytest -q
```

This workspace already has a `.venv` backed by a local Python 3.13 runtime in `.python-runtime/`; the system Python was not modified. These environment directories are excluded from version control.

Run a small binary/multiclass experiment or reproduce all four required tasks:

```sh
.venv/bin/python -m convex_classification.experiments --config configs/smoke.json --output results/smoke
.venv/bin/python -m convex_classification.experiments --config configs/part_a.json --output results/part_a
```

Regenerate plots from saved results without retraining:

```sh
.venv/bin/python -m convex_classification.plotting results/part_a
```

The installed commands `convex-part-a` and `convex-part-a-plots` provide the same entry points. If Matplotlib's default cache directory is unwritable, set `MPLCONFIGDIR` to a writable directory before running plotting commands. All datasets are bundled with scikit-learn; no dataset download is needed.

## Build the LaTeX report with Docker

With Docker running, compile the report from the project root:

```sh
sh tools/build_report.sh
```

The script regenerates tables and publication-size vector figures from the saved benchmark, then runs `latexmk` in `texlive/texlive:latest`. It produces [out/report.pdf](out/report.pdf) and saves the compiler output in `out/build.log`. No models are retrained. Set `LATEX_IMAGE` to another compatible image tag or pinned digest if needed. The source is [report/report.tex](report/report.tex); generated inputs are under `report/generated/`.

## What is implemented

- Stable sigmoid, signed-softplus binary loss, and shifted multiclass log-softmax.
- Summed empirical objectives with a final bias coordinate excluded from every quadratic penalty, gradient, and HVP.
- Matrix-free CG with residual stopping, an iteration cap, curvature checks, and a zero-residual exit.
- Newton iterations with a gradient stopping rule, optional linear-system damping, Armijo backtracking, and a steepest-descent fallback when CG cannot produce a valid descent direction.
- Softmax gauge removal through deterministic orthonormal Helmert contrasts: `W = U Q.T`. CG operates on `P × (K-1)` independent parameters.
- Stratified 60/20/20 train/validation/test partitions, fixed seeds, training-only population standardization, constant-feature handling, and saved split indices/statistics.
- Five measured fits after one warm-up per method/task, with single-thread execution and median fit times.
- Saved weights, metrics, warnings, statuses, optimizer histories, source hashes, configuration, versions, and dataset metadata.

Binary logistic regression is consolidated in `binary_logistic.py`; the redundant scalar module `bindary_logistic.py` has been removed. Use `BinaryLogistic.value`, `.probabilities`, and `.predict` for objectives and predictions. The dataset pipeline reuses the existing preprocessing functions.

## Minimal model usage

The model accepts a matrix with the final bias column already appended:

```python
import numpy as np
from convex_classification.binary_logistic import BinaryLogistic
from convex_classification.multiclass import SoftmaxRegression
from convex_classification.optim import newton_cg

X = np.array([[-1., 1.], [1., 1.]])
binary = BinaryLogistic(X, [0, 1], lam=1.)
result = newton_cg(binary)
print(result.status, result.gradient_norm, binary.predict(result.weights))

X3 = np.array([[-1., 1.], [0., 1.], [1., 1.]])
softmax = SoftmaxRegression(X3, [0, 1, 2], lam=1.)
reduced = softmax.reduced()
result = newton_cg(reduced)
W = reduced.expand(result.weights)
print(result.status, W.sum(axis=1), softmax.probabilities(W))
```

## Files and outputs

| Path | Purpose |
|---|---|
| [out/report.pdf](out/report.pdf) | Compiled LaTeX report with derivations, measured tables, and vector plots |
| [report/report.tex](report/report.tex) | Editable LaTeX source |
| [report/PART_A.md](report/PART_A.md) | Plain-text companion: derivations, gauge, algorithms, and verification |
| [src/convex_classification/binary_logistic.py](src/convex_classification/binary_logistic.py) | Binary objective, derivatives, probabilities |
| [src/convex_classification/multiclass.py](src/convex_classification/multiclass.py) | Full and reduced-coordinate softmax objectives |
| [src/convex_classification/optim.py](src/convex_classification/optim.py) | Self-contained CG, Newton, and Armijo routines |
| [src/convex_classification/telemetry.py](src/convex_classification/telemetry.py) | Scoped instrumentation for pinned sklearn baselines |
| [configs/part_a.json](configs/part_a.json) | Full experiment settings |
| [results/part_a/SUMMARY.md](results/part_a/SUMMARY.md) | Generated comparison table and measurement qualifications |
| `results/part_a/raw/` | Per-fit JSON metrics and compressed NumPy weight files |
| `results/part_a/histories/` | Custom and instrumented baseline convergence records |
| `results/part_a/figures/` | Convergence, fit-time, and held-out log-loss figures |
| `results/part_a/metadata.json` | Environment, configuration, source fingerprints, split indices/statistics |

## Comparison conventions and limits

The objective is **sum loss + `(lambda/2)` feature-weight penalty**, so equivalent unweighted scikit-learn fits use **`C = 1/lambda`**. Intercepts are fitted separately in sklearn and never supplied as penalized features. See the derivation and independent internal-loss equivalence checks in [the Part A report](report/PART_A.md).

The baseline configuration fixes `lambda=1` before observing held-out results; it does not perform hyperparameter selection. Validation and test metrics are reported separately. SAGA iterations are epochs and cannot be compared directly with Newton/L-BFGS outer iterations. Final gradient norms are recomputed with the same project routines, since native stopping rules differ.

For sklearn Newton–CG and L-BFGS, continuous histories and work counters come from a **separate deterministic instrumentation fit**. Clean baseline fit timings exclude that instrumentation. Instrumented time traces include diagnostic overhead and should not be interpreted as clean timing benchmarks. SAGA's compiled loop does not expose per-epoch parameters or internal loss/gradient counts: those counts remain null, CG/HVP counts are zero, and plots show only its measured final point. Full histories are never synthesized from restarted fits.

Part B's nonstandard activations are not implemented in this change. The broader [project plan](PROJECT_PLAN.md), [first-person walkthrough](MY_PROJECT_WALKTHROUGH.md), and [lecture knowledge model](KNOWLEDGE_MODEL.md) retain that future scope.

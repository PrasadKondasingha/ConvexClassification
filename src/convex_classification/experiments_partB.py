"""Part B experiments: monotone activations through the Part A Newton-CG pipeline.

Methods (all optimized by the SAME optim.newton_cg, options and data splits):
  standard : Part A model (sigmoid for binary, softmax for multiclass, gauge-reduced)
  arctan   : monotone Model with sigma = 1/2 + arctan(u)/pi (multiclass: elementwise,
             one-vs-rest style, NOT softmax)

Objective values are comparable only between runs of the same method: phi* is
defined up to an additive constant and the multiclass models differ.  Plots
therefore show gradient norm and suboptimality f - f*_method.
"""
import argparse
import json
from dataclasses import asdict
from pathlib import Path
from statistics import median

import numpy as np
from scipy.special import expit, softmax
from threadpoolctl import threadpool_limits

from . import experiments as A
from .data import TASKS, prepare_task
from .monotone_activation import Model
from .optim import SolverOptions, newton_cg

METHODS = ('standard', 'arctan')


def _probabilities(model, weights, X):
    if isinstance(model, Model):
        return model.probabilities(weights, X)
    scores = X @ weights
    return expit(scores) if scores.ndim == 1 else softmax(scores, axis=1)


def evaluate(model, weights, X, y, eps=1e-12, bins=10):
    """log loss + accuracy + ECE.  For monotone models log loss is a calibration
    diagnostic on sigma(u) (renormalized over classes if multiclass)."""
    p = np.clip(_probabilities(model, weights, X), eps, 1-eps)
    if p.ndim == 1:
        log_loss = -np.mean(y*np.log(p) + (1-y)*np.log(1-p))
        pred, conf = (p >= .5).astype(int), np.maximum(p, 1-p)
    else:
        log_loss = -np.mean(np.log(p[np.arange(len(y)), y]))
        pred, conf = p.argmax(axis=1), p.max(axis=1)
    correct = (pred == y).astype(float)
    edges = np.linspace(.5 if p.ndim == 1 else 1/p.shape[1], 1., bins+1)
    ece = 0.
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean()*abs(correct[m].mean() - conf[m].mean())
    return {'log_loss': float(log_loss), 'accuracy': float(correct.mean()), 'ece': float(ece)}


def fit(data, method, lam, options):
    if method == 'standard':
        model = data.objective(lam)
        weights, result, work = A._custom_fit(model, options)
    else:
        model = Model(data.X_train, data.y_train, lam)
        result = newton_cg(model, options=options)
        weights = result.weights
        work = {'cg_iterations': result.cg_iterations, 'hvp_evaluations': result.counts.hvp,
                'objective_evaluations': result.counts.objective,
                'gradient_evaluations': result.counts.gradient}
    return model, weights, result, work


def run(config, output, plots=True):
    options = SolverOptions(**config['solver'])
    output = Path(output)
    for sub in ('raw', 'histories', 'figures'):
        (output/sub).mkdir(parents=True, exist_ok=True)
    runs = []
    with threadpool_limits(limits=1):
        for task in config['tasks']:
            data = prepare_task(task, seed=config['seed'], test_fraction=config['test_fraction'],
                                validation_fraction=config['validation_fraction'])
            for method in config['methods']:
                for rep in range(-config['warmups'], config['repeats']):
                    model, weights, result, work = fit(data, method, config['lam'], options)
                    if rep < 0:
                        continue
                    row = dict(task=task, method=method, repetition=rep, fit_seconds=result.elapsed_seconds,
                               iterations=result.iterations, objective=model.value(weights),
                               gradient_norm=float(np.linalg.norm(model.gradient(weights))),
                               converged=result.converged, status=result.status, **work)
                    for split in ('validation', 'test'):
                        row.update({f'{split}_{k}': v for k, v in
                                    evaluate(model, weights, getattr(data, 'X_'+split), getattr(data, 'y_'+split)).items()})
                    runs.append(row)
                    if rep == 0:
                        (output/'histories'/f'{task}_{method}.json').write_text(
                            json.dumps([asdict(h) for h in result.history], indent=1))
                print(f"{task:18s} {method:9s} f={row['objective']:.6f} |g|={row['gradient_norm']:.2e} "
                      f"outer={row['iterations']} cg={row['cg_iterations']} hvp={row['hvp_evaluations']} {row['status']}", flush=True)
        (output/'raw/runs.json').write_text(json.dumps(runs, indent=1))
        (output/'metadata.json').write_text(json.dumps({'config': config}, indent=1))
        A._write_summary(output, runs)          # summary.csv + SUMMARY.md (same columns as Part A)
        text = (output/'SUMMARY.md').read_text().replace('Part A experiment results', 'Part B experiment results')
        text += ('\nObjectives are comparable only within a method (phi* has an arbitrary additive constant; '
                 'multiclass arctan is elementwise, not softmax). For the arctan model, "log loss" is a '
                 'calibration diagnostic on sigma(u), renormalized over classes when K>2.\n')
        (output/'SUMMARY.md').write_text(text)
        _write_calibration(output, runs)
        if plots:
            make_plots(output)
    return runs


def _write_calibration(output, runs):
    lines = ['task,method,median_test_ece,median_val_log_loss']
    for task in dict.fromkeys(r['task'] for r in runs):
        for method in dict.fromkeys(r['method'] for r in runs if r['task'] == task):
            g = [r for r in runs if r['task'] == task and r['method'] == method]
            lines.append(f"{task},{method},{median(r['test_ece'] for r in g):.5f},"
                         f"{median(r['validation_log_loss'] for r in g):.5f}")
    (output/'calibration.csv').write_text('\n'.join(lines)+'\n')


def make_plots(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output = Path(output)
    tasks = list(dict.fromkeys(r['task'] for r in json.loads((output/'raw/runs.json').read_text())))
    xs = [('iteration', 'Outer iteration'), ('hvp_evaluations', 'Cumulative HVPs'),
          ('elapsed_seconds', 'Trace elapsed time (s)')]
    for task in tasks:
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        for path in sorted((output/'histories').glob(f'{task}_*.json')):
            method = path.stem[len(task)+1:]
            h = json.loads(path.read_text())
            f = np.array([r['objective'] for r in h]); g = np.array([r['gradient_norm'] for r in h])
            sub = np.maximum(f - f[-1], 1e-16)          # suboptimality w.r.t. this method's own final value
            for j, (key, label) in enumerate(xs):
                x = [r[key] for r in h]
                axes[0, j].plot(x, g, marker='.', label=method)
                axes[1, j].plot(x[:-1], sub[:-1], marker='.', label=method)
                axes[1, j].set_xlabel(label)
        axes[0, 0].set_ylabel('Gradient norm'); axes[1, 0].set_ylabel('f - f* (own method)')
        for ax in axes.ravel():
            ax.set_yscale('log'); ax.grid(True, alpha=.25)
        for ax in axes[:, 0]:
            ax.set_xscale('symlog', linthresh=1)
        for ax in axes[:, 2]:
            ax.set_xscale('symlog', linthresh=1e-4)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(task + ' - Part B Newton-CG convergence')
        fig.tight_layout(); fig.savefig(output/'figures'/f'{task}_partB_convergence.png', dpi=150)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, default=Path('configs/part_b.json'))
    ap.add_argument('--output', type=Path, default=Path('results/part_b'))
    ap.add_argument('--no-plots', action='store_true')
    a = ap.parse_args()
    run(json.loads(a.config.read_text()), a.output, plots=not a.no_plots)


if __name__ == '__main__':
    main()
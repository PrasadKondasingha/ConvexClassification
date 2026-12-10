import argparse
import csv
import json
from pathlib import Path


def make_plots(output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output)
    (output / "figures").mkdir(exist_ok=True)
    rows = list(csv.DictReader((output / "summary.csv").open()))
    for task in dict.fromkeys(r["task"] for r in rows):
        group = [r for r in rows if r["task"] == task]
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        for row in group:
            method = row["method"]
            history = json.loads(
                (output / "histories" / f"{task}_{method}.json").read_text()
            )
            for ax, field, label in zip(
                axes,
                ["iteration", "hvp_evaluations", "elapsed_seconds"],
                [
                    "Iterations / SAGA epochs",
                    "Cumulative HVP evaluations",
                    "Trace elapsed time (s)",
                ],
                strict=True,
            ):
                if history and not (field == "hvp_evaluations" and method == "lbfgs"):
                    ax.plot(
                        [r[field] for r in history],
                        [r["objective"] for r in history],
                        marker=".",
                        label=method,
                    )
                else:
                    x = {
                        "iteration": float(row["iterations"]),
                        "hvp_evaluations": float(row["hvp_evaluations"]),
                        "elapsed_seconds": float(row["median_fit_seconds"]),
                    }[field]
                    ax.scatter(
                        [x],
                        [float(row["objective"])],
                        marker="x",
                        s=45,
                        label=method + " (final only)",
                    )
                ax.set_xlabel(label)
                ax.set_ylabel("Regularized training objective (sum)")
                ax.set_yscale("log")
                ax.grid(True, alpha=0.25)
        axes[0].legend(fontsize=8)
        axes[0].set_xscale("symlog", linthresh=1)
        axes[0].set_xlabel("Iterations / SAGA epochs (symlog)")
        axes[2].set_xscale("symlog", linthresh=0.0001)
        fig.suptitle(
            task
            + " — Part A convergence; baseline trace timing includes instrumentation"
        )
        fig.tight_layout()
        fig.savefig(output / "figures" / f"{task}_convergence.png", dpi=150)
        plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        methods = [r["method"] for r in group]
        axes[0].bar(methods, [float(r["median_fit_seconds"]) for r in group])
        axes[0].set_ylabel("Median clean fit time (s)")
        axes[1].bar(methods, [float(r["test_log_loss"]) for r in group])
        axes[1].set_ylabel("Test log loss (mean)")
        for ax in axes:
            ax.tick_params(axis="x", labelrotation=25)
            ax.grid(axis="y", alpha=0.25)
        fig.suptitle(task + " — fixed objective and preprocessing")
        fig.tight_layout()
        fig.savefig(output / "figures" / f"{task}_comparison.png", dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Plot saved Part A experiment results."
    )
    parser.add_argument("output", type=Path, nargs="?", default=Path("results/part_a"))
    make_plots(parser.parse_args().output)


if __name__ == "__main__":
    main()

"""Make the results table and the two figures in the README from the recorded runs."""

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

import mnist
from experiment import RESULTS

FIGURES = RESULTS.parent / "figures"
INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
COLOURS = {"NumPy": "#257de0", "Keras": "#f47230"}


def load_runs(version):
    paths = sorted(RESULTS.glob(f"{version.lower()}-seed*.json"))
    return [json.loads(path.read_text()) for path in paths]


def write_table(runs):
    lines = ["| Version | Seed 0 | Seed 1 | Seed 2 | Mean |", "|---|---|---|---|---|"]
    for version, results in runs.items():
        accuracies = [run["test_accuracy"] for run in results]
        cells = [f"{accuracy:.2%}" for accuracy in [*accuracies, np.mean(accuracies)]]
        lines.append(f"| {' | '.join([version, *cells])} |")
    table = "\n".join(lines) + "\n"
    (RESULTS / "comparison.md").write_text(table)
    print(table)


def draw_learning_curves(runs):
    figure, axes = plt.subplots(figsize=(8, 4), layout="constrained")
    for version, results in runs.items():
        for i, run in enumerate(results):
            accuracy = run["history"]["validation_accuracy"]
            epochs = range(1, len(accuracy) + 1)
            label = version if i == 0 else None
            axes.plot(epochs, accuracy, color=COLOURS[version], linewidth=2, alpha=0.8, label=label)
    axes.set_title("Validation accuracy, three runs of each version", loc="left", color=INK)
    axes.set_xlabel("Epoch", color=SOFT)
    axes.set_xticks([1, 5, 10, 15, 20])
    axes.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    axes.tick_params(colors=SOFT, length=0)
    axes.grid(axis="y", color=GRID)
    axes.set_axisbelow(True)
    axes.spines[:].set_visible(False)
    axes.legend(frameon=False, loc="lower right", labelcolor=INK)
    figure.savefig(FIGURES / "learning-curves.png", dpi=160)


def draw_shared_mistakes(runs):
    """Draw every test digit that all runs of both versions misread in the same way."""
    mistakes = [run["test_mistakes"] for results in runs.values() for run in results]
    missed = set.intersection(*(set(run) for run in mistakes))
    shared = set.intersection(*(set(run.items()) for run in mistakes))
    print(f"All {len(mistakes)} runs misread {len(missed)} digits, {len(shared)} in the same way.")

    _, _, (images, labels) = mnist.load()
    columns = 9
    rows = -(-len(shared) // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(9, 1.24 * rows), layout="constrained")
    for spot in axes.flat:
        spot.axis("off")
    for spot, (index, answer) in zip(
        axes.flat, sorted((int(index), answer) for index, answer in shared), strict=False
    ):
        spot.imshow(images[index].reshape(28, 28), cmap="gray_r")
        spot.set_title(f"{labels[index]} read as {answer}", fontsize=9, color=INK)
    figure.savefig(FIGURES / "shared-mistakes.png", dpi=130)


def main():
    FIGURES.mkdir(exist_ok=True)
    runs = {version: load_runs(version) for version in COLOURS}
    write_table(runs)
    draw_learning_curves(runs)
    draw_shared_mistakes(runs)


if __name__ == "__main__":
    main()

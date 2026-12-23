"""Check the backpropagation against numerical gradients on the full-size network.

A numerical gradient is how much the loss changes when one weight moves a little up and a little
down. It uses only the forward pass, so it cannot repeat a mistake in the backpropagation.
"""

import numpy as np

from experiment import RESULTS, SIZES
from network import MLP, softmax_cross_entropy

STEP = 1e-6
ENTRIES = 1000


def numerical_gradient(network, array, entry, images, labels):
    original = array.flat[entry]
    losses = []
    for value in (original + STEP, original - STEP):
        array.flat[entry] = value
        _, logits = network.forward(images)
        losses.append(softmax_cross_entropy(logits, labels)[0])
    array.flat[entry] = original
    return (losses[0] - losses[1]) / (2 * STEP)


def largest_errors(network, images, labels, rng):
    """For each parameter array, return the largest error divided by the largest gradient.

    Arrays with more than ENTRIES entries are checked at ENTRIES random places.
    """
    _, gradients = network.loss_and_gradients(images, labels)
    errors = []
    for array, gradient in zip(network.parameters, gradients, strict=True):
        entries = rng.permutation(array.size)[:ENTRIES]
        numerical = [numerical_gradient(network, array, i, images, labels) for i in entries]
        errors.append(np.abs(gradient.flat[entries] - numerical).max() / np.abs(gradient).max())
    return errors


def main():
    rng = np.random.default_rng(0)
    network = MLP(SIZES, rng, dtype=np.float64)
    images = rng.normal(size=(8, SIZES[0]))
    labels = rng.integers(SIZES[-1], size=8)

    lines = ["| Parameters | Shape | Entries checked | Largest error |", "|---|---|---|---|"]
    errors = largest_errors(network, images, labels, rng)
    for i, (array, error) in enumerate(zip(network.parameters, errors, strict=True)):
        name = f"{'Bias' if i % 2 else 'Weights'} {i // 2 + 1}"
        shape = " × ".join(map(str, array.shape))
        checked = min(array.size, ENTRIES)
        lines.append(f"| {name} | {shape} | {checked:,} of {array.size:,} | {error:.1e} |")
    table = "\n".join(lines) + "\n"
    (RESULTS / "gradient-check.md").write_text(table)
    print(table)


if __name__ == "__main__":
    main()

"""Give both versions the same starting weights and batches, and see how far they drift apart.

This runs in double precision, so that rounding errors stay far smaller than any real difference.
The momentum is 0.90625 here because TensorFlow rounds 0.9 to single precision even then, and that
alone would make the two drift apart.
"""

import keras
import numpy as np

import mnist
import train_keras
from experiment import RESULTS, SIZES
from network import MLP, SGD

LEARNING_RATE = 0.05
MOMENTUM = 0.90625
BATCH_SIZE = 128
UPDATES = 430  # one epoch


def main():
    keras.config.set_floatx("float64")
    (images, labels), _, _ = mnist.load()
    images = images.astype(np.float64)
    network = MLP(SIZES, np.random.default_rng(0), dtype=np.float64)
    optimiser = SGD(network.parameters, MOMENTUM)
    model = train_keras.build()
    model.set_weights(network.parameters)
    model.optimizer.learning_rate = LEARNING_RATE
    model.optimizer.momentum = MOMENTUM

    lines = ["| Updates | Loss | Largest difference in any weight |", "|---|---|---|"]
    for update in range(1, UPDATES + 1):
        batch = slice((update - 1) * BATCH_SIZE, update * BATCH_SIZE)
        loss, gradients = network.loss_and_gradients(images[batch], labels[batch])
        optimiser.step(gradients, LEARNING_RATE)
        model.train_on_batch(images[batch], labels[batch])
        if update in (1, 10, 100, UPDATES):
            pairs = zip(network.parameters, model.get_weights(), strict=True)
            difference = max(np.abs(ours - theirs).max() for ours, theirs in pairs)
            lines.append(f"| {update} | {loss:.4f} | {difference:.1e} |")
    table = "\n".join(lines) + "\n"
    (RESULTS / "parity-check.md").write_text(table)
    print(table)


if __name__ == "__main__":
    main()

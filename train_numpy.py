"""Train the NumPy network on MNIST and save the results as JSON."""

import numpy as np

import mnist
from experiment import DECAY, MOMENTUM, SIZES, parse_options, save_results
from network import MLP, SGD


def train(training, validation, epochs, batch_size, learning_rate, seed):
    """Return the network as it was after its best epoch, and the history of every epoch."""
    images, labels = training
    validation_images, validation_labels = validation
    rng = np.random.default_rng(seed)
    network = MLP(SIZES, rng)
    optimiser = SGD(network.parameters, MOMENTUM)
    history = {"learning_rate": [], "training_loss": [], "validation_accuracy": []}
    best_accuracy = -1

    for epoch in range(epochs):
        rate = learning_rate * DECAY**epoch
        total_loss = 0
        order = rng.permutation(len(labels))
        for start in range(0, len(labels), batch_size):
            batch = order[start : start + batch_size]
            loss, gradients = network.loss_and_gradients(images[batch], labels[batch])
            optimiser.step(gradients, rate)
            total_loss += float(loss) * len(batch)

        accuracy = float(np.mean(network.predict(validation_images) == validation_labels))
        history["learning_rate"].append(rate)
        history["training_loss"].append(total_loss / len(labels))
        history["validation_accuracy"].append(accuracy)
        print(f"Epoch {epoch + 1}: loss {total_loss / len(labels):.4f}, validation {accuracy:.2%}")
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_parameters = [array.copy() for array in network.parameters]

    for array, best in zip(network.parameters, best_parameters, strict=True):
        array[...] = best
    return network, history


def main():
    options = parse_options(__doc__)
    training, validation, (test_images, test_labels) = mnist.load()
    network, history = train(training, validation, **options)
    predicted = network.predict(test_images)
    save_results("numpy", {"numpy": np.__version__}, options, history, predicted, test_labels)


if __name__ == "__main__":
    main()

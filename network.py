"""A multilayer perceptron and its optimiser, written with NumPy only."""

from itertools import pairwise

import numpy as np


def log_softmax(logits):
    # Subtracting the largest logit does not change the result and keeps exp() from overflowing.
    shifted = logits - logits.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def softmax_cross_entropy(logits, labels):
    """Return the mean loss of the batch and its gradient with respect to the logits."""
    log_probabilities = log_softmax(logits)
    rows = np.arange(len(labels))
    loss = -log_probabilities[rows, labels].mean()
    gradient = np.exp(log_probabilities)
    gradient[rows, labels] -= 1
    return loss, gradient / len(labels)


class MLP:
    """Fully connected layers with ReLU between them. The last layer returns raw logits."""

    def __init__(self, sizes, rng, dtype=np.float32):
        self.layers = []
        for fan_in, fan_out in pairwise(sizes):
            he_scale = np.sqrt(2 / fan_in)
            weights = rng.normal(0, he_scale, (fan_in, fan_out)).astype(dtype)
            self.layers.append((weights, np.zeros(fan_out, dtype)))

    @property
    def parameters(self):
        """The arrays themselves, as [weights 1, bias 1, weights 2, bias 2, ...]."""
        return [array for layer in self.layers for array in layer]

    def forward(self, images):
        """Return the input of each layer, and the logits."""
        inputs = [images]
        for weights, bias in self.layers[:-1]:
            inputs.append(np.maximum(inputs[-1] @ weights + bias, 0))
        weights, bias = self.layers[-1]
        return inputs, inputs[-1] @ weights + bias

    def predict(self, images):
        _, logits = self.forward(images)
        return logits.argmax(axis=1)

    def loss_and_gradients(self, images, labels):
        """Backpropagation. The gradients are in the same order as `parameters`."""
        inputs, logits = self.forward(images)
        loss, delta = softmax_cross_entropy(logits, labels)
        gradients = []
        for i in reversed(range(len(self.layers))):
            weights, _ = self.layers[i]
            gradients = [inputs[i].T @ delta, delta.sum(axis=0), *gradients]
            if i > 0:
                delta = (delta @ weights.T) * (inputs[i] > 0)
        return loss, gradients


class SGD:
    """Gradient descent with momentum, using the same update rule as Keras."""

    def __init__(self, parameters, momentum):
        self.parameters = parameters
        self.momentum = momentum
        self.velocities = [np.zeros_like(parameter) for parameter in parameters]

    def step(self, gradients, learning_rate):
        for parameter, velocity, gradient in zip(
            self.parameters, self.velocities, gradients, strict=True
        ):
            velocity *= self.momentum
            velocity -= learning_rate * gradient
            parameter += velocity

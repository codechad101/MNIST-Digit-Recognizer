from functools import partial

import numpy as np
import pytest

from network import MLP, SGD, softmax_cross_entropy
from train_numpy import train


@pytest.fixture
def noise():
    """Random images with random labels: there is nothing to learn, only to memorise."""
    rng = np.random.default_rng(0)
    return rng.random((32, 784), np.float32), rng.integers(10, size=32)


def flat_weights(network):
    return np.concatenate([array.ravel() for array in network.parameters])


def test_memorises_a_tiny_batch(noise):
    images, labels = noise
    network, history = train(noise, noise, epochs=40, batch_size=8, learning_rate=0.05, seed=0)
    assert history["training_loss"][-1] < 0.01
    np.testing.assert_array_equal(network.predict(images), labels)


def test_returns_the_weights_of_the_first_of_the_best_epochs(noise):
    # Validation uses the training images here, so every epoch after they are memorised is a tie.
    run = partial(train, noise, noise, batch_size=8, learning_rate=0.05, seed=0)
    network, history = run(epochs=40)
    best = history["validation_accuracy"].index(1) + 1
    assert 1 < best < 40
    stopped_there, _ = run(epochs=best)
    np.testing.assert_array_equal(flat_weights(network), flat_weights(stopped_there))


def test_same_seed_gives_the_same_weights(noise):
    def weights(seed):
        network, _ = train(noise, noise, epochs=2, batch_size=8, learning_rate=0.05, seed=seed)
        return flat_weights(network)

    np.testing.assert_array_equal(weights(seed=1), weights(seed=1))
    assert not np.array_equal(weights(seed=1), weights(seed=2))


def test_every_epoch_uses_all_images_once_in_a_new_order(noise, monkeypatch):
    images, _ = noise
    used = []
    learn = MLP.loss_and_gradients

    def record(network, images, labels):
        used.extend(images[:, 0])
        return learn(network, images, labels)

    monkeypatch.setattr(MLP, "loss_and_gradients", record)
    train(noise, noise, epochs=2, batch_size=7, learning_rate=0.05, seed=0)
    first, second = used[:32], used[32:]
    assert sorted(first) == sorted(second) == sorted(images[:, 0])
    assert first != second
    assert list(images[:, 0]) not in (first, second)


def test_training_loss_is_the_mean_over_all_images(noise):
    # With a learning rate of 0 the weights never change, so the loss of the epoch has to equal
    # the loss of all images together, although the last batch is smaller than the others.
    images, labels = noise
    network, history = train(noise, noise, epochs=1, batch_size=7, learning_rate=0, seed=0)
    _, logits = network.forward(images)
    expected, _ = softmax_cross_entropy(logits, labels)
    assert history["training_loss"] == [pytest.approx(expected, rel=1e-5)]


def test_learning_rate_decays_once_per_epoch(noise, monkeypatch):
    rates = []
    monkeypatch.setattr(SGD, "step", lambda self, gradients, rate: rates.append(rate))
    _, history = train(noise, noise, epochs=3, batch_size=16, learning_rate=0.1, seed=0)
    assert rates == pytest.approx([0.1, 0.1, 0.09, 0.09, 0.081, 0.081])
    assert history["learning_rate"] == pytest.approx([0.1, 0.09, 0.081])

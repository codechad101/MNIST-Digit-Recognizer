import numpy as np
import pytest

from experiment import SIZES
from gradient_check import largest_errors
from network import MLP, SGD, softmax_cross_entropy


def test_loss_and_gradient_match_values_worked_out_by_hand():
    # The logits are logarithms, so the softmax is 1/8, 2/8, 5/8 in the first row and 1/3, 1/3, 1/3
    # in the second.
    logits = np.log([[1.0, 2.0, 5.0], [1.0, 1.0, 1.0]])
    loss, gradient = softmax_cross_entropy(logits, np.array([2, 1]))
    assert loss == pytest.approx((np.log(8 / 5) + np.log(3)) / 2)
    np.testing.assert_allclose(gradient, [[1 / 16, 2 / 16, -3 / 16], [1 / 6, -2 / 6, 1 / 6]])


def test_huge_logits_stay_finite():
    logits = np.array([[1e4, 0, -1e4]], np.float32)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        loss, gradient = softmax_cross_entropy(logits, np.array([2]))
    assert loss == 2e4
    np.testing.assert_array_equal(gradient, [[1, 0, -1]])


@pytest.fixture
def small():
    """A network small enough for the gradient check to cover every weight and bias."""
    rng = np.random.default_rng(0)
    network = MLP((20, 16, 12, 10), rng, dtype=np.float64)
    return network, rng.normal(size=(8, 20)), rng.integers(10, size=8), rng


def test_backpropagation_matches_numerical_gradients(small):
    errors = largest_errors(*small)
    assert len(errors) == 6
    assert max(errors) < 1e-7


@pytest.mark.parametrize("array", range(6))
def test_gradient_check_notices_an_error_of_one_percent(small, array, monkeypatch):
    network = small[0]
    correct = network.loss_and_gradients

    def slightly_wrong(images, labels):
        loss, gradients = correct(images, labels)
        gradients[array] *= 1.01
        return loss, gradients

    monkeypatch.setattr(network, "loss_and_gradients", slightly_wrong)
    assert largest_errors(*small)[array] > 1e-3


def test_he_initialisation():
    for weights, bias in MLP(SIZES, np.random.default_rng(0)).layers:
        assert weights.std() == pytest.approx(np.sqrt(2 / len(weights)), rel=0.05)
        assert not bias.any()


def test_momentum_matches_two_steps_worked_out_by_hand():
    parameter = np.array([1.0])
    optimiser = SGD([parameter], momentum=0.9)
    optimiser.step([np.array([1.0])], learning_rate=0.1)
    assert parameter == pytest.approx(0.9)  # the velocity is -0.1
    optimiser.step([np.array([1.0])], learning_rate=0.01)
    assert parameter == pytest.approx(0.8)  # the velocity is 0.9 * -0.1 - 0.01 = -0.1

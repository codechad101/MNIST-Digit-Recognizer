# Handwritten digits with NumPy

[![tests](https://github.com/codechad101/MNIST-Digit-Recognizer/actions/workflows/tests.yml/badge.svg)](https://github.com/codechad101/MNIST-Digit-Recognizer/actions/workflows/tests.yml)

A neural network that reads handwritten digits, written with NumPy only: the layers, the loss, the backpropagation and
the optimiser. It gets 98.2% of the MNIST test digits right, and so does the same network in Keras. Given the same
starting weights, the two still agree to 15 decimal places after a whole epoch.

## Results

Both versions have the same layers (784, 256, 128 and 10 units), the same images, batch size, optimiser and learning
rates, and were trained three times for 20 epochs. This is their accuracy on the 10,000 test images:

| Version | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|
| NumPy | 98.23% | 98.21% | 98.27% | 98.24% |
| Keras | 98.02% | 98.23% | 98.26% | 98.17% |

The means are 0.07 points apart, and the Keras runs alone are up to 0.24 points apart, so neither version is better.

![Validation accuracy per epoch for three runs of each version. All six end between 98.2% and 98.5%](figures/learning-curves.png)

The 60,000 training images are split into 55,000 for training and 5,000 for validation. Each run keeps the weights of
the epoch with the best validation accuracy and then uses the test images once.

## Is the backpropagation right?

Good accuracy does not prove it. A network with a small mistake in its gradients often still learns, only a little worse.
So there are two direct checks.

**Against the loss itself.** [`gradient_check.py`](gradient_check.py) moves one weight a little, measures how much the
loss changes, and compares that with the gradient from backpropagation. The error is relative to the largest gradient:

| Parameters | Shape | Entries checked | Largest error |
|---|---|---|---|
| Weights 1 | 784 × 256 | 1,000 of 200,704 | 3.4e-09 |
| Bias 1 | 256 | 256 of 256 | 4.0e-09 |
| Weights 2 | 256 × 128 | 1,000 of 32,768 | 1.8e-09 |
| Bias 2 | 128 | 128 of 128 | 2.8e-09 |
| Weights 3 | 128 × 10 | 1,000 of 1,280 | 7.3e-10 |
| Bias 3 | 10 | 10 of 10 | 1.8e-09 |

The tests repeat this on a smaller network for every weight. They also make each gradient wrong by 1% on purpose and
expect the check to notice.

**Against Keras.** [`parity_check.py`](parity_check.py) gives both versions the same starting weights and the same
batches of digits, and compares all 235,146 weights and biases:

| Updates | Loss | Largest difference in any weight |
|---|---|---|
| 1 | 2.3236 | 5.6e-17 |
| 10 | 1.2222 | 1.1e-16 |
| 100 | 0.3446 | 3.9e-16 |
| 430 | 0.2110 | 5.0e-16 |

This check runs in double precision with a momentum of 0.90625. With the usual 0.9 the two versions drift apart, because
TensorFlow rounds 0.9 to single precision even in a double-precision model, and training makes that tiny difference grow.

## What it gets wrong

All six networks misread 79 of the test digits, and give the same wrong answer for 54 of them. These are the 54:

![54 handwritten digits, each with its label and the wrong answer that all six networks gave](figures/shared-mistakes.png)

Different starting weights do not help here, and neither does another library. The network sees an image as 784 separate
numbers and is never told which pixels are next to each other. A convolutional network uses that.
[cifar100-cnn](https://github.com/codechad101/cifar100-cnn) is one, for colour photos.

## Run it

This needs Python 3.12 or newer. The first run downloads MNIST (11 MB) and checks its SHA-256.

```bash
git clone https://github.com/codechad101/MNIST-Digit-Recognizer.git
cd MNIST-Digit-Recognizer
pip install -r requirements.txt
python train_numpy.py
python gradient_check.py
```

Training takes about a minute on a laptop. `python train_numpy.py --help` lists the options.

The comparison also needs TensorFlow and Matplotlib. TensorFlow does not support Python 3.15 yet, so use 3.12, 3.13 or
3.14 for this part:

```bash
pip install -r requirements-compare.txt
python train_keras.py
python parity_check.py
python compare.py
```

`compare.py` makes the results table and both figures from the files in [`results`](results).

## Files

| File | Contents |
|---|---|
| [`network.py`](network.py) | The network, the loss, backpropagation, and gradient descent with momentum |
| [`train_numpy.py`](train_numpy.py) | The training loop |
| [`train_keras.py`](train_keras.py) | The same network and training in Keras |
| [`mnist.py`](mnist.py) | Download, checksum and split |
| [`experiment.py`](experiment.py) | The settings both versions share |
| [`tests`](tests) | 19 tests, which need no download |

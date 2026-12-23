"""Download MNIST once, check it against a known SHA-256, and return a fixed split."""

import hashlib
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np

# Both values come from Keras's own loader, keras/src/datasets/mnist.py.
URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"

CACHE = Path(__file__).parent / "data" / "mnist.npz"
TRAINING_SIZE = 55_000


def load():
    """Return three (images, labels) pairs: training, validation and test.

    The first 55,000 of the 60,000 training images are for training and the last 5,000 for
    validation. Images are rows of 784 numbers from 0 to 1.
    """
    if not CACHE.exists():
        CACHE.parent.mkdir(exist_ok=True)
        urlretrieve(URL, CACHE)
    digest = hashlib.sha256(CACHE.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError(f"{CACHE} has SHA-256 {digest}, not {SHA256}. Delete it and try again.")

    with np.load(CACHE) as archive:
        images, labels = flatten(archive["x_train"]), archive["y_train"]
        test = flatten(archive["x_test"]), archive["y_test"]
    training = images[:TRAINING_SIZE], labels[:TRAINING_SIZE]
    validation = images[TRAINING_SIZE:], labels[TRAINING_SIZE:]
    return training, validation, test


def flatten(images):
    return images.reshape(len(images), -1).astype(np.float32) / 255

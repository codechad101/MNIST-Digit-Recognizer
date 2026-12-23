import hashlib

import numpy as np
import pytest

import mnist


def test_corrupted_file_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(mnist, "CACHE", tmp_path / "mnist.npz")
    mnist.CACHE.write_bytes(b"half a download")
    with pytest.raises(ValueError, match="SHA-256"):
        mnist.load()


def test_split_is_the_first_55000_and_the_last_5000(tmp_path, monkeypatch):
    # The first two pixels of each fake image hold its position in the file.
    images = np.zeros((60_000, 28, 28), np.uint8)
    images[:, 0, 0], images[:, 0, 1] = np.divmod(np.arange(60_000), 256)
    labels = np.arange(60_000) % 10
    monkeypatch.setattr(mnist, "CACHE", tmp_path / "mnist.npz")
    np.savez(
        mnist.CACHE, x_train=images, y_train=labels, x_test=images[:10_000], y_test=labels[:10_000]
    )
    monkeypatch.setattr(mnist, "SHA256", hashlib.sha256(mnist.CACHE.read_bytes()).hexdigest())

    expected = np.arange(55_000), np.arange(55_000, 60_000), np.arange(10_000)
    for (pixels, digits), positions in zip(mnist.load(), expected, strict=True):
        assert pixels.shape == (len(positions), 784)
        np.testing.assert_array_equal(np.rint(pixels[:, :2] * 255) @ [256, 1], positions)
        np.testing.assert_array_equal(digits, positions % 10)

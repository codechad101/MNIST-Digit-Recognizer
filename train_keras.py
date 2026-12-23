"""Train the same network with Keras: same layers, split, batches, optimiser and schedule."""

import keras
import tensorflow as tf

import mnist
from experiment import DECAY, MOMENTUM, SIZES, parse_options, save_results


def dense(size, activation=None):
    # The initialiser called "he_normal" in Keras cuts off the tails of the distribution. This one
    # does not, like network.py. Each layer needs its own, or they all draw the same numbers.
    he = keras.initializers.VarianceScaling(2, mode="fan_in", distribution="untruncated_normal")
    return keras.layers.Dense(size, activation, kernel_initializer=he)


def build():
    hidden = [dense(size, "relu") for size in SIZES[1:-1]]
    model = keras.Sequential([keras.Input((SIZES[0],)), *hidden, dense(SIZES[-1])])
    model.compile(
        optimizer=keras.optimizers.SGD(momentum=MOMENTUM),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    return model


def train(training, validation, epochs, batch_size, learning_rate, seed):
    """Return the model as it was after its best epoch, and the history of every epoch."""
    keras.utils.set_random_seed(seed)
    model = build()
    schedule = keras.callbacks.LearningRateScheduler(lambda epoch, _: learning_rate * DECAY**epoch)
    # With this much patience it never stops early. It only restores the best epoch at the end.
    restore_best = keras.callbacks.EarlyStopping(
        monitor="val_accuracy", mode="max", patience=epochs, restore_best_weights=True
    )
    log = model.fit(
        *training,
        batch_size=batch_size,
        epochs=epochs,
        validation_data=validation,
        callbacks=[schedule, restore_best],
        verbose=2,
    ).history
    history = {
        "learning_rate": log["learning_rate"],
        "training_loss": log["loss"],
        "validation_accuracy": log["val_accuracy"],
    }
    return model, history


def main():
    options = parse_options(__doc__)
    training, validation, (test_images, test_labels) = mnist.load()
    model, history = train(training, validation, **options)
    predicted = model.predict(test_images, verbose=0).argmax(axis=1)
    versions = {"keras": keras.__version__, "tensorflow": tf.__version__}
    save_results("keras", versions, options, history, predicted, test_labels)


if __name__ == "__main__":
    main()

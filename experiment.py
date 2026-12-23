"""What the two training scripts share: settings, command line options and the results file."""

import argparse
import json
import platform
from pathlib import Path

import numpy as np

SIZES = (784, 256, 128, 10)
MOMENTUM = 0.9
DECAY = 0.9  # the learning rate is multiplied by this after every epoch

RESULTS = Path(__file__).parent / "results"


def parse_options(description):
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--epochs", type=int, default=20, help="passes over the training set")
    parser.add_argument("--batch-size", type=int, default=128, help="images per update")
    parser.add_argument("--learning-rate", type=float, default=0.05, help="in the first epoch")
    parser.add_argument("--seed", type=int, default=0, help="for the weights and the shuffling")
    return vars(parser.parse_args())


def save_results(name, versions, options, history, predicted, labels):
    """Write results/<name>-seed<seed>.json. `predicted` and `labels` belong to the test set."""
    best = int(np.argmax(history["validation_accuracy"]))
    mistakes = np.flatnonzero(predicted != labels)
    results = {
        "test_accuracy": 1 - len(mistakes) / len(labels),
        "validation_accuracy": history["validation_accuracy"][best],
        "best_epoch": best + 1,
        "options": options | {"sizes": SIZES, "momentum": MOMENTUM, "decay": DECAY},
        "versions": {"python": platform.python_version(), **versions},
        "history": history,
        "test_mistakes": {int(index): int(predicted[index]) for index in mistakes},
    }
    path = RESULTS / f"{name}-seed{options['seed']}.json"
    path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Epoch {best + 1} was best. Test accuracy {results['test_accuracy']:.2%}. Saved {path}")

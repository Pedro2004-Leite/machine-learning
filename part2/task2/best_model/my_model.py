"""Task 2 predictor: PN class in {0, 1, 2, 3} for one day (with its lag columns)."""

import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import utils  # noqa: E402


def load_model(model_path):
    """Return the fitted predictor and plain numerical state."""
    with open(model_path, "rb") as handle:
        return pickle.load(handle)


def predict(model, day_and_lag_features_df):
    """Return a finite NumPy array with shape (1,) holding the predicted class."""
    pred = utils.predict_class(model, day_and_lag_features_df)
    return np.asarray([int(pred[0])], dtype=int)

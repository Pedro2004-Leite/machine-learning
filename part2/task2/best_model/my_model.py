"""Task 2: predict Pseudo-nitzschia concentration class in {0, 1, 2, 3}."""

import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import utils  # noqa: E402


def load_model(model_path):
    target = Path(model_path)
    if target.is_dir():
        target = target / "model.pkl"
    with open(target, "rb") as f:
        return pickle.load(f)


def predict(model, day_and_lag_features_df):
    """Discrete PN class label in {0, 1, 2, 3}, as a 1D NumPy array of shape (1,)."""
    return utils.predict_classes(model, day_and_lag_features_df)
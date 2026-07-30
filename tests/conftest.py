"""
Shared pytest setup.

Points the app at a throwaway model bundle and a throwaway SQLite
database *before* app.main is imported anywhere in the test suite,
so tests never touch the real artifacts/model_bundle.pt or
predictions.db used by a running dev server.
"""
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

from training.model import BinaryClassifier

TEST_INPUT_FEATURES = 4

_TEST_DIR = Path(tempfile.mkdtemp(prefix="ml_reliability_tests_"))
_BUNDLE_PATH = _TEST_DIR / "model_bundle.pt"
_DB_PATH = _TEST_DIR / "test_predictions.db"


def _build_test_bundle() -> dict:
    torch.manual_seed(0)
    model = BinaryClassifier(input_features=TEST_INPUT_FEATURES)

    return {
        "model_state_dict": model.state_dict(),
        "input_features": TEST_INPUT_FEATURES,
        "scaler_mean": np.zeros(
            TEST_INPUT_FEATURES, dtype=np.float32
        ),
        "scaler_scale": np.ones(
            TEST_INPUT_FEATURES, dtype=np.float32
        ),
        "feature_names": [
            f"feature_{i}" for i in range(TEST_INPUT_FEATURES)
        ],
        "classification_threshold": 0.5,
    }


if not _BUNDLE_PATH.exists():
    torch.save(_build_test_bundle(), _BUNDLE_PATH)

# Must be set before `app.main` (and therefore `app.model_service`,
# `app.database`) is imported by any test module.
os.environ.setdefault("MODEL_BUNDLE_PATH", str(_BUNDLE_PATH))
os.environ.setdefault("DATABASE_URL", f"sqlite:///{_DB_PATH}")

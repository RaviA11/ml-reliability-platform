"""
Centralized configuration for training, monitoring, and the
model-promotion gate.

These values were previously duplicated as inline constants across
training/train_torch.py, monitoring/*.py, and training/promote.py.
Keeping them here means a threshold only has to change in one place,
and makes the operating assumptions of the whole platform visible
from a single file.
"""
from pathlib import Path

# --- Training ---
RANDOM_STATE = 42
TEST_SIZE = 0.20
VALIDATION_SIZE = 0.25  # fraction of the train+val split held out for validation
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 30

ARTIFACT_DIR = Path("artifacts")
BUNDLE_FILENAME = "model_bundle.pt"

# --- Prediction monitoring (monitoring/report.py) ---
LOW_CONFIDENCE_THRESHOLD = 0.60
LOW_CONFIDENCE_ALERT_FRACTION = 0.20
LATENCY_ALERT_THRESHOLD_MS = 100.0

# --- Drift detection (monitoring/drift.py) ---
MEAN_SHIFT_THRESHOLD = 0.75
DRIFTED_FEATURE_FRACTION_THRESHOLD = 0.20

# --- Performance monitoring (monitoring/performance.py) ---
MINIMUM_LABELED_SAMPLES = 30
ACCURACY_THRESHOLD = 0.90
F1_THRESHOLD = 0.90

# --- Model promotion gate (training/promote.py) ---
MINIMUM_ACCURACY = 0.90
MINIMUM_F1_SCORE = 0.90
MAXIMUM_ACCURACY_REGRESSION = 0.002
MAXIMUM_F1_REGRESSION = 0.002
MAXIMUM_ROC_AUC_REGRESSION = 0.01
MINIMUM_MEANINGFUL_IMPROVEMENT = 0.001

"""Portable paths; datasets and weights live outside the source tree."""

import os
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("MVSEG_PROJECT_ROOT", Path(__file__).resolve().parent)
)
training_root = os.environ.get("MVSEG_DATA_ROOT", str(PROJECT_ROOT / "data/cityscapes"))
validation_root = training_root

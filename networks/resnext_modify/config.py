"""Path to the ResNeXt-101 32x4d ImageNet checkpoint."""

import os
from pathlib import Path

_ROOT = Path(os.environ.get("MVSEG_PROJECT_ROOT", Path(__file__).resolve().parents[2]))
resnext_101_32_path = os.environ.get(
    "MVSEG_PRETRAINED", str(_ROOT / "weights/resnext_101_32x4d.pth")
)

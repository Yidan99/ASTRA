"""Independent NumPy evaluation of saved integer-ID predictions and their manifest."""

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from experiment_utils import sha256, write_json


def reference_hist(prediction, target, num_classes=19):
    prediction = np.asarray(prediction)
    target = np.asarray(target)
    if target.ndim != 2 or target.shape != prediction.shape:
        raise ValueError("Expected aligned 2D integer-ID PNGs")
    valid = target != 255
    if np.any((target[valid] < 0) | (target[valid] >= num_classes)) or np.any(
        (prediction < 0) | (prediction >= num_classes)
    ):
        raise ValueError("Out-of-range class IDs")
    hist = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(hist, (target[valid].astype(int), prediction[valid].astype(int)), 1)
    return hist


def reference_scores(hist):
    if not hist.sum():
        raise ValueError("Cannot evaluate an empty or entirely ignored target set")
    ious = []
    for c in range(len(hist)):
        union = int(hist[c].sum() + hist[:, c].sum() - hist[c, c])
        ious.append(float(hist[c, c]) / union if union else None)
    present = [x for x in ious if x is not None]
    return {
        "miou": sum(present) / len(present),
        "pixel_accuracy": float(np.trace(hist)) / int(hist.sum()),
        "per_class_iou": ious,
        "valid_pixels": int(hist.sum()),
    }


def evaluate_seg_results(folder, epoch=None):
    root = Path(folder)
    manifest_path = root / "predictions_manifest.json"
    if not manifest_path.is_file():
        raise ValueError("Missing predictions_manifest.json.")
    manifest = json.loads(manifest_path.read_text())
    samples = manifest["samples"]
    if (
        not samples
        or len(samples) != manifest["count"]
        or len({s["sample_id"] for s in samples}) != len(samples)
    ):
        raise ValueError("Empty, duplicate, or incomplete prediction manifest")
    hist = np.zeros((19, 19), np.int64)
    initial_hist = np.zeros_like(hist)
    initial_count = 0
    for row in samples:
        if row["split"] != manifest["split"]:
            raise ValueError("Mixed splits in inference output")
        paths = {k: root / row[k] for k in ["target", "prediction"]}
        for key, path in paths.items():
            if sha256(path) != row[key + "_sha256"]:
                raise ValueError("Output hash mismatch: " + str(path))
        with Image.open(paths["target"]) as im:
            target = np.array(im)
        with Image.open(paths["prediction"]) as im:
            prediction = np.array(im)
        hist += reference_hist(prediction, target)
        if "initial" in row:
            with Image.open(root / row["initial"]) as im:
                initial_hist += reference_hist(np.array(im), target)
            initial_count += 1
    if initial_count not in (0, len(samples)):
        raise ValueError("Incomplete initial predictions")
    result = reference_scores(hist)
    result.update({"samples": len(samples), "confusion": hist.tolist()})
    if initial_count:
        result["initial"] = reference_scores(initial_hist)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder")
    p.add_argument("--output")
    args = p.parse_args()
    result = evaluate_seg_results(args.folder)
    if args.output:
        if Path(args.output).exists():
            raise FileExistsError(args.output)
        write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

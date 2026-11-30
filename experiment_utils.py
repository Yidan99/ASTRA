"""Experiment utilities: sample identities, metrics, optimizer groups, and run metadata."""

import hashlib
import json
import math
import os
import platform
import importlib.metadata
import random
import shutil
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from dataset.Dataset import CITYSCAPES_COLORMAP

IMPLEMENTATION_VERSION = "mvseg-region-0.1.0"
SOURCE_ROOT = Path(__file__).resolve().parent


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    def clean(x):
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, float) and not math.isfinite(x):
            return None
        if isinstance(x, Path):
            return str(x)
        if isinstance(x, np.generic):
            return clean(x.item())
        return x

    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(clean(value), indent=2, ensure_ascii=False, allow_nan=False)
    )
    temporary.replace(path)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def source_manifest(root=SOURCE_ROOT):
    """Hash only maintained runtime/config/test files, independent of run location."""
    root = Path(root)
    paths = list(root.glob("*.py"))
    for folder in ("dataset", "networks", "tests", "scripts", "configs"):
        paths.extend(
            p
            for p in (root / folder).rglob("*")
            if p.is_file()
            and "__pycache__" not in p.parts
            and p.suffix in (".py", ".sh", ".json")
        )
    paths.extend(
        root / name
        for name in ("requirements.txt", "environment.yml")
        if (root / name).is_file()
    )
    return [
        {"path": str(p.relative_to(root)), "sha256": sha256(p)}
        for p in sorted(set(paths), key=lambda p: str(p.relative_to(root)))
    ]


def create_run(output_root, name, config, run_dir=None):
    stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%f%z")
    path = Path(run_dir) if run_dir else Path(output_root) / (stamp + "_" + name)
    path.mkdir(parents=True, exist_ok=False)
    manifest = source_manifest()
    for item in manifest:
        dest = path / "source" / item["path"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SOURCE_ROOT / item["path"], dest)
    provenance = {
        "implementation_version": IMPLEMENTATION_VERSION,
        "effective_config": config,
        "argv": sys.argv,
        "python": sys.executable,
        "python_version": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda_runtime": torch.version.cuda,
        "packages": {
            name: importlib.metadata.version(name)
            for name in ["torchvision", "Pillow", "scikit-image", "scipy"]
        },
        "gpu_names": [
            torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
        ],
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "source_files": manifest,
        "source_digest": hashlib.sha256(
            json.dumps(manifest, sort_keys=True).encode()
        ).hexdigest(),
    }
    write_json(path / "run_manifest.json", provenance)
    print("RUN_DIR=" + str(path.resolve()), flush=True)
    return path, provenance


def dataset_manifest(dataset):
    files = sorted(
        {
            p
            for sample in dataset.data_list
            for p in sample["img_paths"] + sample["gt_paths"]
            if p is not None
        }
    )
    metadata = []
    for name in files:
        info = Path(name).stat()
        metadata.append(
            {"path": name, "size": info.st_size, "mtime_ns": info.st_mtime_ns}
        )
    return {
        "split": dataset.split,
        "root": dataset.root_dir,
        "normalize": dataset.normalize,
        "resize": dataset.resize,
        "img_num": dataset.img_num,
        "inpair_skip": dataset.inpair_skip,
        "label_encoding": dataset.label_encoding,
        "filter_summary": dataset.filter_summary,
        "samples": dataset.data_list,
        "file_metadata": metadata,
        "integrity_scope": "file size and modification time",
    }


def optimizer_groups(model, finetune_lr, scratch_lr):
    base = model.module if hasattr(model, "module") else model
    pretrained = list(base.backbone.backbone.parameters())
    ids = {id(p) for p in pretrained}
    scratch = [p for p in base.parameters() if p.requires_grad and id(p) not in ids]
    pretrained = [p for p in pretrained if p.requires_grad]
    groups = [
        {"name": "pretrained_resnext", "params": pretrained, "lr": finetune_lr},
        {"name": "scratch", "params": scratch, "lr": scratch_lr},
    ]
    actual = [id(p) for g in groups for p in g["params"]]
    expected = {id(p) for p in base.parameters() if p.requires_grad}
    if (
        not all(g["params"] for g in groups)
        or len(actual) != len(set(actual))
        or set(actual) != expected
    ):
        raise ValueError("Optimizer groups must be nonempty, disjoint and exhaustive")
    return groups


def warmup_cosine(update, total_updates, warmup_updates):
    if not 0 <= update < total_updates:
        raise ValueError("Update outside schedule")
    warmup_updates = min(max(0, warmup_updates), total_updates)
    if update < warmup_updates:
        return (update + 1) / warmup_updates
    progress = (update - warmup_updates) / max(1, total_updates - warmup_updates)
    return 0.5 * (1 + math.cos(math.pi * progress))


def fast_hist(pred, gt, num_classes=19, ignore_index=255):
    valid = gt != ignore_index
    labels = gt[valid].long()
    pred = pred[valid].long()
    if torch.any(
        (labels < 0) | (labels >= num_classes) | (pred < 0) | (pred >= num_classes)
    ):
        raise ValueError("Invalid target or prediction class ID")
    return torch.bincount(
        labels * num_classes + pred, minlength=num_classes**2
    ).reshape(num_classes, num_classes)


def scores_from_hist(hist):
    h = np.asarray(hist, dtype=np.int64)
    if h.sum() == 0:
        raise ValueError("Cannot evaluate zero supervised pixels")
    union = h.sum(0) + h.sum(1) - h.diagonal()
    iou = np.divide(
        h.diagonal(), union, out=np.full(h.shape[0], np.nan), where=union > 0
    )
    return {
        "miou": float(np.nanmean(iou)),
        "pixel_accuracy": float(h.diagonal().sum() / h.sum()),
        "per_class_iou": iou.tolist(),
        "valid_pixels": int(h.sum()),
    }


def compute_miou(hist):
    result = scores_from_hist(hist.detach().cpu().numpy())
    return result["miou"], result["per_class_iou"]


def segmentation_outputs(output):
    if isinstance(output, torch.Tensor):
        return output, None
    if not isinstance(output, (tuple, list)) or len(output) < 2:
        raise TypeError("Expected logits or model output tuple")
    return output[0], output[1]


def save_label_image(labels, path):
    labels = np.asarray(labels, dtype=np.int64)
    if np.any((labels != 255) & ((labels < 0) | (labels >= 19))):
        raise ValueError("Invalid labels")
    Image.fromarray(labels.astype(np.uint8), mode="L").save(path)


def save_color_image(labels, path):
    labels = np.asarray(labels, dtype=np.int64)
    rgb = np.zeros((*labels.shape, 3), dtype=np.uint8)
    for color, index in CITYSCAPES_COLORMAP.items():
        rgb[labels == index] = color
    Image.fromarray(rgb).save(path)


def check_nonempty_loader(loader, role):
    if len(loader) == 0:
        raise ValueError(
            role + " has no batches; check filtering, batch size and drop_last"
        )


def rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def load_checkpoint_strict(model, checkpoint):
    state = checkpoint.get("model", checkpoint)
    if state and all(k.startswith("module.") for k in state):
        state = {k[7:]: v for k, v in state.items()}
    return model.load_state_dict(state, strict=True)

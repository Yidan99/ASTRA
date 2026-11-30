"""Checkpoint inference with saved train-ID predictions."""

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from config import PROJECT_ROOT, validation_root
from dataset.Dataset import CityscapesSeqDataLoad
from experiment_utils import (
    IMPLEMENTATION_VERSION,
    create_run,
    dataset_manifest,
    write_json,
    sha256,
    load_checkpoint_strict,
    fast_hist,
    scores_from_hist,
    save_label_image,
    save_color_image,
    check_nonempty_loader,
    source_manifest,
    seed_everything,
)
from training_core import TensorOutputs


def checkpoint_config(checkpoint, model_name=None):
    if checkpoint.get("implementation_version") != IMPLEMENTATION_VERSION:
        raise ValueError("Checkpoint implementation mismatch.")
    config = checkpoint["effective_config"]
    if model_name is not None and model_name != config["model"]:
        raise ValueError("Requested model disagrees with checkpoint configuration")
    return config


def load_model(model_name, ckpt_path, gpu_ids=None, num_gpus=1, strict=True):
    """Load a checkpoint on one GPU."""
    if not strict:
        raise ValueError("Checkpoint loading requires strict=True")
    if gpu_ids is not None or num_gpus != 1:
        raise ValueError("Use the evaluation CLI for device selection or multiple GPUs")
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    config = checkpoint_config(checkpoint, model_name)
    digest = hashlib.sha256(
        json.dumps(source_manifest(), sort_keys=True).encode()
    ).hexdigest()
    if checkpoint.get("source_digest") != digest:
        raise ValueError(
            "Source differs from training; load from its saved source snapshot"
        )
    model = importlib.import_module("networks." + config["model"]).MVT_Network(
        pretrained=False
    )
    load_checkpoint_strict(model, checkpoint)
    model = model.cuda().eval()
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True)
    p.add_argument(
        "--model", default=None, help="Model name from the checkpoint configuration"
    )
    p.add_argument("--split", choices=["train", "val"], default="val")
    p.add_argument("--gpu", default=None)
    p.add_argument(
        "--batchsize", type=int, default=2, help="Global inference batch size"
    )
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--data_root", default=validation_root)
    p.add_argument(
        "--output_root",
        "--save_dir",
        dest="output_root",
        default=str(PROJECT_ROOT / "runs"),
    )
    p.add_argument("--run_dir", default=None)
    p.add_argument("--num_classes", type=int, default=19)
    a = p.parse_args()
    if a.num_classes != 19:
        raise ValueError("Cityscapes checkpoint has 19 classes")
    if a.gpu is not None:
        if os.environ.get("SLURM_JOB_ID") and a.gpu != os.environ.get(
            "CUDA_VISIBLE_DEVICES"
        ):
            raise ValueError("Respect Slurm CUDA_VISIBLE_DEVICES; omit --gpu")
        os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    ck = torch.load(a.ckpt, map_location="cpu")
    cfg = checkpoint_config(ck, a.model)
    seed_everything(cfg["seed"])
    run, prov = create_run(
        a.output_root,
        "eval_" + cfg["model"] + "_" + a.split,
        {
            "checkpoint_config": cfg,
            "evaluation": vars(a),
            "checkpoint_sha256": sha256(a.ckpt),
        },
        a.run_dir,
    )
    if prov["source_digest"] != ck["source_digest"]:
        raise ValueError(
            "Source differs from training; run inference from the saved source snapshot"
        )
    ds = CityscapesSeqDataLoad(
        a.data_root,
        split=a.split,
        img_num=cfg["img_num"],
        inpair_skip=cfg["inpair_skip"],
        resize=tuple(cfg["resize"]),
        normalize=cfg["normalize"],
        label_encoding=cfg["label_encoding"],
    )
    write_json(run / "dataset.json", dataset_manifest(ds))
    loader = DataLoader(
        ds,
        batch_size=a.batchsize,
        num_workers=a.num_workers,
        shuffle=False,
        pin_memory=True,
    )
    check_nonempty_loader(loader, "inference")
    raw = importlib.import_module("networks." + cfg["model"]).MVT_Network(
        pretrained=False
    )
    load_checkpoint_strict(raw, ck)
    del ck
    net = TensorOutputs(raw.cuda()).eval()
    if torch.cuda.device_count() > 1:
        net = torch.nn.DataParallel(net)
    hist = torch.zeros(19, 19, dtype=torch.int64, device="cuda")
    initial_hist = torch.zeros_like(hist)
    records = []
    with torch.no_grad():
        for sample in loader:
            output = net(
                sample["images"].cuda(non_blocking=True),
                sample["contour"].cuda(non_blocking=True),
            )
            target = sample["semantics"][:, 0, 0].cuda(non_blocking=True)
            if not torch.isfinite(output[0]).all():
                raise FloatingPointError("Nonfinite inference logits")
            pred = output[0].argmax(1)
            hist += fast_hist(pred, target)
            initial = output[1].argmax(1) if len(output) > 1 else None
            if initial is not None:
                initial_hist += fast_hist(initial, target)
            for j, sid in enumerate(sample["sample_id"]):
                folder = run / "predictions" / sid
                folder.mkdir(parents=True, exist_ok=False)
                truth = target[j].cpu().numpy()
                prediction = pred[j].cpu().numpy()
                for name, arr in [("target", truth), ("prediction", prediction)]:
                    save_label_image(arr, folder / (name + "_ids.png"))
                    save_color_image(arr, folder / (name + "_color.png"))
                if initial is not None:
                    save_label_image(
                        initial[j].cpu().numpy(), folder / "initial_ids.png"
                    )
                record = {
                    "sample_id": sid,
                    "split": a.split,
                    "target_source": sample["target_path"][j],
                    "frames": [paths[j] for paths in sample["image_paths"]],
                    "target": str((folder / "target_ids.png").relative_to(run)),
                    "prediction": str((folder / "prediction_ids.png").relative_to(run)),
                    "target_sha256": sha256(folder / "target_ids.png"),
                    "prediction_sha256": sha256(folder / "prediction_ids.png"),
                }
                if initial is not None:
                    record["initial"] = str(
                        (folder / "initial_ids.png").relative_to(run)
                    )
                records.append(record)
            if len(records) % 50 == 0:
                print(f"EVALUATED {len(records)}/{len(ds)}", flush=True)
    if len(records) != len(ds) or len({r["sample_id"] for r in records}) != len(ds):
        raise ValueError("Inference sample identity/count mismatch")
    result = scores_from_hist(hist.cpu().numpy())
    result["samples"] = len(records)
    result["confusion"] = hist.cpu().tolist()
    if initial_hist.sum() > 0:
        result["initial"] = scores_from_hist(initial_hist.cpu().numpy())
    write_json(
        run / "predictions_manifest.json",
        {
            "split": a.split,
            "checkpoint_sha256": sha256(a.ckpt),
            "source_digest": prov["source_digest"],
            "count": len(ds),
            "samples": records,
        },
    )
    write_json(run / "metrics.json", result)
    write_json(run / "COMPLETED.json", {"samples": len(ds)})
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

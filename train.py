"""Cityscapes sequence segmentation training and validation."""

import argparse
import importlib
import json
import math
import os
import shutil
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from config import PROJECT_ROOT, training_root, validation_root
from dataset.Dataset import CityscapesSeqDataLoad
from experiment_utils import (
    IMPLEMENTATION_VERSION,
    create_run,
    dataset_manifest,
    optimizer_groups,
    warmup_cosine,
    fast_hist,
    compute_miou,
    scores_from_hist,
    seed_everything,
    seed_worker,
    write_json,
    rng_state,
    load_checkpoint_strict,
    check_nonempty_loader,
    sha256,
)
from training_core import TensorOutputs, finish_update


def parser(default_model="MVT_network"):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["MVT_network"], default=default_model)
    p.add_argument("--exp", default="region")
    p.add_argument(
        "--gpu",
        default=None,
        help="Optional visible GPU IDs; otherwise respect Slurm allocation",
    )
    p.add_argument("--batchsize", type=int, default=2, help="Per-GPU batch size")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--accum_steps", type=int, default=1)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--warmup_epochs", type=int, default=1)
    p.add_argument("--finetune_lr", type=float, default=1e-5)
    p.add_argument("--scratch_lr", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=2020)
    p.add_argument("--scale", type=int, default=416)
    p.add_argument("--data_root", default=training_root)
    p.add_argument("--output_root", default=str(PROJECT_ROOT / "runs"))
    p.add_argument("--run_dir", default=None, help="New output directory")
    p.add_argument(
        "--resume",
        default=None,
        help="Checkpoint for epoch-boundary resume",
    )
    p.add_argument("--diagnostic_train_samples", type=int, default=0)
    p.add_argument("--diagnostic_val_samples", type=int, default=0)
    return p


def create_dataloader(
    train_root,
    val_root,
    batch_size,
    num_workers,
    seed=2020,
    scale=416,
    train_limit=0,
    val_limit=0,
):
    datasets = [
        CityscapesSeqDataLoad(root, split=split, resize=(scale, scale), normalize=True)
        for root, split in [(train_root, "train"), (val_root, "val")]
    ]
    gen = torch.Generator().manual_seed(seed)
    loaders = []
    for index, (ds, limit) in enumerate(zip(datasets, [train_limit, val_limit])):
        selected = Subset(ds, list(range(min(limit, len(ds))))) if limit else ds
        loader = DataLoader(
            selected,
            batch_size=batch_size,
            shuffle=index == 0,
            drop_last=index == 0,
            num_workers=num_workers,
            pin_memory=True,
            worker_init_fn=seed_worker,
            generator=gen if index == 0 else None,
        )
        check_nonempty_loader(loader, ["train", "val"][index])
        loaders.append(loader)
    return loaders, datasets, gen


@torch.no_grad()
def validate(net, loader, device):
    net.eval()
    hist = torch.zeros(19, 19, dtype=torch.int64, device=device)
    initial_hist = torch.zeros_like(hist)
    loss_sum = 0.0
    pixels = 0
    seen = []
    for sample in loader:
        target = sample["semantics"][:, 0, 0].to(device, non_blocking=True)
        outputs = net(
            sample["images"].to(device, non_blocking=True),
            sample["contour"].to(device, non_blocking=True),
        )
        logits = outputs[0]
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite validation logits")
        loss_sum += F.cross_entropy(
            logits, target, ignore_index=255, reduction="sum"
        ).item()
        pixels += int((target != 255).sum())
        hist += fast_hist(logits.argmax(1), target)
        if len(outputs) > 1:
            initial_hist += fast_hist(outputs[1].argmax(1), target)
        seen.extend(sample["sample_id"])
    if len(seen) != len(loader.dataset) or len(set(seen)) != len(seen):
        raise ValueError("Validation omitted or duplicated sample IDs")
    result = scores_from_hist(hist.cpu().numpy())
    result.update(
        {
            "ce_loss": loss_sum / pixels,
            "samples": len(seen),
            "confusion": hist.cpu().tolist(),
        }
    )
    if initial_hist.sum() > 0:
        result["initial"] = scores_from_hist(initial_hist.cpu().numpy())
    return result


def save_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)
    write_json(
        path.with_suffix(".sha256.json"),
        {"sha256": sha256(path), "epoch": state["epoch"]},
    )


def main(default_model="MVT_network"):
    from cli_config import parse_training_args

    args = parse_training_args(parser(default_model))
    if (
        min(args.batchsize, args.accum_steps, args.epochs, args.scale) < 1
        or args.warmup_epochs < 0
    ):
        raise ValueError("Invalid training budget or shape")
    if args.model == "MVT_network" and (args.scale < 16 or args.scale % 16):
        raise ValueError("MVT_network --scale must be a positive multiple of 16")
    if args.model == "MVT_network" and args.batchsize < 2:
        raise ValueError(
            "MVT_network training needs at least 2 samples per GPU for ASPP BatchNorm"
        )
    if args.gpu is not None:
        if os.environ.get("SLURM_JOB_ID") and args.gpu != os.environ.get(
            "CUDA_VISIBLE_DEVICES"
        ):
            raise ValueError("Respect Slurm CUDA_VISIBLE_DEVICES; omit --gpu")
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    if not torch.cuda.is_available():
        raise RuntimeError("This model requires a GPU compute allocation")
    seed_everything(args.seed)
    device = torch.device("cuda")
    ngpu = torch.cuda.device_count()
    batch_size = args.batchsize * ngpu
    if args.batchsize < 2:
        raise ValueError(
            "ASPP pooled BatchNorm requires at least two examples per GPU in training"
        )
    loaders, datasets, generator = create_dataloader(
        args.data_root,
        args.data_root,
        batch_size,
        args.num_workers,
        args.seed,
        args.scale,
        args.diagnostic_train_samples,
        args.diagnostic_val_samples,
    )
    train_loader, val_loader = loaders
    updates_per_epoch = math.ceil(len(train_loader) / args.accum_steps)
    total_updates = args.epochs * updates_per_epoch
    warmup_updates = args.warmup_epochs * updates_per_epoch
    config = vars(args).copy()
    config.update(
        {
            "normalize": True,
            "label_encoding": "labelIds",
            "img_num": 3,
            "inpair_skip": 2,
            "resize": [args.scale, args.scale],
            "num_classes": 19,
            "global_batch_size": batch_size,
            "num_gpus": ngpu,
            "drop_last_train": True,
            "updates_per_epoch": updates_per_epoch,
            "total_updates": total_updates,
            "warmup_updates": warmup_updates,
            "aspp_dilations": [6, 12, 18],
            "attention_backend": "4D_SDPA_query_tiles_CPB_checkpointed",
            "attention_scale": "learned_cosine_temperature",
            "optimizer": "Adam",
            "betas": [0.9, 0.99],
            "eps": 6e-8,
            "clip_norm": 12.0,
            "loss": "final_logits_cross_entropy",
            "train_samples_per_epoch": len(train_loader) * batch_size,
            "train_dropped_per_epoch": len(train_loader.dataset)
            - len(train_loader) * batch_size,
        }
    )
    if args.model == "MVT_network":
        config.update(
            {
                "candidate_region_budget": 2,
                "retained_region_budget": 2,
                "contour_refinement": True,
                "contour_large_area_fraction": 0.2,
                "contour_split_rounds": 2,
                "small_region_area_fraction": 0.005,
                "fusion_gate": "retained_submask_union",
                "used_frame_offsets": [0, 4],
            }
        )
    run, provenance = create_run(
        args.output_root, args.exp + "_" + args.model, config, args.run_dir
    )
    for ds in datasets:
        write_json(run / (ds.split + "_dataset.json"), dataset_manifest(ds))
    if not args.resume:
        from networks.resnext_modify.config import resnext_101_32_path

        write_json(
            run / "pretrained_weight.json",
            {"path": resnext_101_32_path, "sha256": sha256(resnext_101_32_path)},
        )
    raw = (
        importlib.import_module("networks." + args.model)
        .MVT_Network(pretrained=not bool(args.resume))
        .to(device)
    )
    groups = optimizer_groups(raw, args.finetune_lr, args.scratch_lr)
    names = {id(p): n for n, p in raw.named_parameters()}
    write_json(
        run / "optimizer_groups.json",
        [
            {
                "name": g["name"],
                "base_lr": g["lr"],
                "parameters": [names[id(p)] for p in g["params"]],
                "numel": sum(p.numel() for p in g["params"]),
            }
            for g in groups
        ],
    )
    opt = torch.optim.Adam(
        groups, betas=(0.9, 0.99), eps=6e-8, weight_decay=args.weight_decay
    )
    net = TensorOutputs(raw)
    if ngpu > 1:
        net = torch.nn.DataParallel(net)
    start_epoch = 1
    update = 0
    best = -1.0
    best_epoch = None
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu")
        if ck.get("implementation_version") != IMPLEMENTATION_VERSION:
            raise ValueError("Checkpoint implementation mismatch for resume.")
        prior = ck["effective_config"]
        mutable = {
            "resume",
            "run_dir",
            "output_root",
            "exp",
            "num_workers",
            "gpu",
            "config",
        }
        if any(prior.get(k) != v for k, v in config.items() if k not in mutable):
            raise ValueError(
                "Resume configuration differs from the saved training protocol"
            )
        if ck["source_digest"] != provenance["source_digest"]:
            raise ValueError("Resume source differs")
        load_checkpoint_strict(raw, ck)
        opt.load_state_dict(ck["optimizer"])
        start_epoch = ck["epoch"] + 1
        update = ck["update"]
        best = ck["best_miou"]
        best_epoch = ck["best_epoch"]
        if start_epoch > args.epochs:
            raise ValueError("Checkpoint already finished this training budget")
        import random, numpy as np

        random.setstate(ck["rng"]["python"])
        np.random.set_state(ck["rng"]["numpy"])
        torch.set_rng_state(ck["rng"]["torch"])
        torch.cuda.set_rng_state_all(ck["rng"]["cuda"])
        generator.set_state(ck["loader_generator"])
        write_json(
            run / "resume_parent.json",
            {
                "path": str(Path(args.resume).resolve()),
                "sha256": sha256(args.resume),
                "parent_run": ck["run_dir"],
                "best_epoch": best_epoch,
            },
        )
        prior_best = (
            Path(args.resume)
            if ck["epoch"] == best_epoch
            else Path(args.resume).parent / "best_miou.pth"
        )
        if not prior_best.is_file():
            raise FileNotFoundError(
                "Resume requires the previous best checkpoint: " + str(prior_best)
            )
        best_state = torch.load(prior_best, map_location="cpu")
        if (
            best_state["epoch"] != best_epoch
            or best_state["best_miou"] != best
            or best_state["source_digest"] != provenance["source_digest"]
        ):
            raise ValueError("Previous best checkpoint does not match resume history")
        shutil.copy2(prior_best, run / "best_miou.pth")
        write_json(
            run / "best_miou.sha256.json",
            {"sha256": sha256(run / "best_miou.pth"), "epoch": best_epoch},
        )
        del best_state, ck
    base_lrs = [args.finetune_lr, args.scratch_lr]
    print(
        json.dumps(
            {
                "config": config,
                "gpus": [torch.cuda.get_device_name(i) for i in range(ngpu)],
            }
        ),
        flush=True,
    )
    for epoch in range(start_epoch, args.epochs + 1):
        started = time.monotonic()
        net.train()
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        pixels = 0
        window_pixels = 0
        seen = []
        hist = torch.zeros(19, 19, dtype=torch.int64, device=device)
        for i, sample in enumerate(train_loader):
            target = sample["semantics"][:, 0, 0].to(device, non_blocking=True)
            logits = net(
                sample["images"].to(device, non_blocking=True),
                sample["contour"].to(device, non_blocking=True),
            )[0]
            loss = F.cross_entropy(logits, target, ignore_index=255, reduction="sum")
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            n = int((target != 255).sum())
            window_pixels += n
            pixels += n
            loss_sum += loss.item()
            seen.extend(sample["sample_id"])
            hist += fast_hist(logits.detach().argmax(1), target)
            if (i + 1) % args.accum_steps == 0 or i + 1 == len(train_loader):
                factor = warmup_cosine(update, total_updates, warmup_updates)
                for g, lr in zip(opt.param_groups, base_lrs):
                    g["lr"] = lr * factor
                representatives = [
                    next(p for p in g["params"] if p.grad is not None)
                    for g in opt.param_groups
                ]
                before = (
                    [p.detach().clone() for p in representatives]
                    if update < 3
                    else None
                )
                norm = finish_update(raw, opt, window_pixels)
                window_pixels = 0
                update += 1
                row = {
                    "epoch": epoch,
                    "batch": i + 1,
                    "update": update,
                    "ce_loss_running": loss_sum / pixels,
                    "lr": [g["lr"] for g in opt.param_groups],
                    "gradient_norm": norm,
                    "elapsed_seconds": time.monotonic() - started,
                }
                if before is not None:
                    row["representative_parameter_update_norm"] = [
                        float((p.detach() - old).norm())
                        for p, old in zip(representatives, before)
                    ]
                with (run / "steps.jsonl").open("a") as f:
                    f.write(json.dumps(row) + "\n")
                if update <= 3 or (i + 1) % 25 == 0:
                    print(json.dumps(row), flush=True)
        if len(seen) != len(train_loader) * batch_size or len(set(seen)) != len(seen):
            raise ValueError("Training sample accounting mismatch")
        train_result = scores_from_hist(hist.cpu().numpy())
        train_result.update({"ce_loss": loss_sum / pixels, "samples": len(seen)})
        validation = validate(net, val_loader, device)
        improved = validation["miou"] > best
        if improved:
            best = validation["miou"]
            best_epoch = epoch
        record = {
            "epoch": epoch,
            "update": update,
            "train": train_result,
            "val": validation,
            "best_miou": best,
            "best_epoch": best_epoch,
            "seconds": time.monotonic() - started,
        }
        write_json(run / f"epoch_{epoch:03d}.json", record)
        write_json(run / f"train_ids_{epoch:03d}.json", seen)
        with (run / "epochs.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(
            json.dumps(
                {k: v for k, v in record.items() if k not in ("train", "val")},
                allow_nan=False,
            )
            + f" train_ce={train_result['ce_loss']:.6f} val_ce={validation['ce_loss']:.6f} miou={validation['miou']:.6f}",
            flush=True,
        )
        state = {
            "model": raw.state_dict(),
            "optimizer": opt.state_dict(),
            "epoch": epoch,
            "update": update,
            "best_miou": best,
            "best_epoch": best_epoch,
            "implementation_version": IMPLEMENTATION_VERSION,
            "effective_config": config,
            "source_digest": provenance["source_digest"],
            "rng": rng_state(),
            "loader_generator": generator.get_state(),
            "run_dir": str(run.resolve()),
        }
        save_checkpoint(run / "last.pth", state)
        if improved:
            save_checkpoint(run / "best_miou.pth", state)
    write_json(
        run / "COMPLETED.json",
        {
            "epochs": args.epochs,
            "updates": update,
            "best_miou": best,
            "best_epoch": best_epoch,
        },
    )
    print("TRAINING_COMPLETED " + str(run), flush=True)


if __name__ == "__main__":
    main()

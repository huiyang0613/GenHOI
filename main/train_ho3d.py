"""Train GenHOI on HO3Dv2 with the shared model and selectable image encoder."""

import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DistributedSampler

from main.config import cfg, fix_seeds
from main.model_ho3d import get_model, verify_backbone_only_change
from main.ho3d_evaluation import evaluate, loader_for, write_json
from common.runtime import load_checkpoint, to_device
from data.ho3d import HO3DDataset


def save_checkpoint(path, model, optimizer, scheduler, epoch, global_step, backbone):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "network": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "lr_scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "dataset": "ho3d",
            "backbone": backbone,
            "split_protocol": cfg.split_protocol,
            "architecture": "shared_genhoi",
        },
        temporary,
    )
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--backbone", choices=("dinov2", "resnet50"), default="dinov2")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--eval-workers", type=int, default=2)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--initialize-from", type=Path)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--max-eval-batches", type=int)
    parser.add_argument("--smoke-evaluate", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.resume and args.initialize_from:
        parser.error("Use either resume or initialize-from")
    if (
        min(
            args.epochs,
            args.batch_size,
            args.eval_batch_size,
            args.eval_every,
            args.save_every,
            args.log_every,
        )
        < 1
        or min(args.workers, args.eval_workers) < 0
    ):
        parser.error(
            "Batch sizes/epochs/intervals must be positive; workers must be nonnegative"
        )
    if any(
        value is not None and value < 1
        for value in (args.max_steps, args.max_eval_batches)
    ):
        parser.error("Step and evaluation-batch limits must be positive")
    if not args.run_name or Path(args.run_name).name != args.run_name:
        parser.error("run-name must be a single directory name")
    cfg.load(args.config, dataset="ho3d")
    distributed = "LOCAL_RANK" in os.environ
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(f"cuda:{local_rank}" if distributed else args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("HO3D training requires CUDA")
    torch.cuda.set_device(device)
    if distributed:
        dist.init_process_group("nccl", timeout=timedelta(minutes=60))
    rank = dist.get_rank() if distributed else 0
    world_size = dist.get_world_size() if distributed else 1
    fix_seeds(args.seed + rank)
    run_dir = Path(cfg.output_dir) / args.run_name
    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=True)
        write_json(run_dir / "arguments.json", vars(args))
    model = get_model(
        "test" if args.resume or args.initialize_from else "train",
        backbone=args.backbone,
    ).to(device)
    if args.backbone == "dinov2":
        verify_backbone_only_change(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, cfg.lr_drop, gamma=cfg.lr_decay_gamma
    )
    start_epoch, global_step, best_adds = 0, 0, float("inf")
    if args.resume or args.initialize_from:
        checkpoint = load_checkpoint(model, args.resume or args.initialize_from)
        if args.resume:
            if "optimizer" not in checkpoint or "lr_scheduler" not in checkpoint:
                raise ValueError(
                    "Resume requires a training checkpoint with optimizer and scheduler state"
                )
            names = set(dict(model.named_parameters()))
            order = [
                key.removeprefix("module.")
                for key in checkpoint["network"]
                if key.removeprefix("module.") in names
            ]
            if order != list(dict(model.named_parameters())):
                raise ValueError(
                    "Optimizer parameter order differs; refusing an unsafe resume"
                )
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["lr_scheduler"])
            start_epoch = int(checkpoint["epoch"]) + 1
            global_step = int(checkpoint.get("global_step", 0))
        del checkpoint
        if args.resume:
            history = args.resume.parent / "evaluation.jsonl"
            if history.is_file():
                for line in history.read_text().splitlines():
                    entry = json.loads(line)
                    group = entry.get("seen") or entry.get("all")
                    if group is not None:
                        best_adds = min(best_adds, float(group["ADDS_cm"]))
    dataset = HO3DDataset("train")
    sampler = (
        DistributedSampler(dataset, shuffle=True, seed=args.seed)
        if distributed
        else None
    )
    train_loader = loader_for(
        dataset,
        args.batch_size,
        args.workers,
        sampler=sampler,
        seed=args.seed + rank,
        training=True,
    )
    validation_loader = (
        loader_for(HO3DDataset("evaluation"), args.eval_batch_size, args.eval_workers)
        if rank == 0
        else None
    )
    if rank == 0:
        architecture = [
            (key, list(value.shape)) for key, value in model.state_dict().items()
        ]
        manifest = {
            "dataset": "ho3d",
            "split_protocol": cfg.split_protocol,
            "checkpoint_selection": "seen-object evaluation ADD-S; no independent validation set",
            "backbone": args.backbone,
            "seed": args.seed,
            "architecture": "shared GenHOI core",
            "epochs": args.epochs,
            "paths": {key: getattr(cfg, key) for key in cfg.PATHS},
            "optimizer": "AdamW",
            "lr": cfg.lr,
            "lr_drop": cfg.lr_drop,
            "lr_decay_gamma": cfg.lr_decay_gamma,
            "minimum_lr": 1e-5,
        }
        manifest.update(
            {
                "world_size": world_size,
                "batch_size_per_gpu": args.batch_size,
                "global_batch_size": world_size * args.batch_size,
                "training_samples": len(dataset),
                "excluded_training_samples": dataset.excluded_samples,
                "evaluation_samples": len(validation_loader.dataset),
                "state_entries": len(architecture),
                "state_schema_sha256": hashlib.sha256(
                    json.dumps(architecture).encode()
                ).hexdigest(),
            }
        )
        write_json(run_dir / "manifest.json", manifest)
        print(
            f"Dataset: {len(dataset)} train, {len(validation_loader.dataset)} evaluation; {len(train_loader)} steps/epoch; GPUs={world_size}",
            flush=True,
        )
    if distributed:
        model = DistributedDataParallel(
            model, device_ids=[local_rank], find_unused_parameters=True
        )
    weights = {
        "sdfhand_loss": cfg.sdf_hand_weight,
        "sdfobj_loss": cfg.sdf_obj_weight,
        "joint_heatmap": cfg.hm_weight,
        "obj_seg": cfg.obj_hm_weight,
        "hand_seg": cfg.obj_hm_weight,
        "obj_rot": cfg.obj_rot_weight,
        "obj_trans": cfg.obj_trans_weight,
        "loss_joint_3d": cfg.joint_weight,
        "loss_joint_cls": cfg.cls_weight,
        "loss_all_joint_3d": cfg.joint_weight,
    }
    steps_this_run = 0
    training_seconds = 0.0
    try:
        for epoch in range(start_epoch, args.epochs):
            if sampler is not None:
                sampler.set_epoch(epoch)
            for group in optimizer.param_groups:
                group["lr"] = max(group["lr"], 1e-5)
            model.train()
            interval_start = time.monotonic()
            for iteration, batch in enumerate(train_loader):
                inputs, targets, metadata = [
                    to_device(value, device) for value in batch
                ]
                optimizer.zero_grad(set_to_none=True)
                outputs = model(
                    inputs,
                    targets,
                    metadata,
                    "train",
                    epoch,
                    iteration / len(train_loader),
                )
                losses = {
                    name: value.mean() * weights.get(name, 1.0)
                    for name, value in outputs.items()
                    if not name.endswith("_out")
                }
                loss = sum(losses.values())
                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Non-finite training loss at epoch={epoch}, batch={iteration}"
                    )
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float("inf"), error_if_nonfinite=True
                )
                optimizer.step()
                steps_this_run += 1
                global_step += 1
                if rank == 0 and (
                    iteration % args.log_every == 0 or steps_this_run == args.max_steps
                ):
                    elapsed = time.monotonic() - interval_start
                    training_seconds += elapsed
                    interval_start = time.monotonic()
                    average = training_seconds / steps_this_run
                    remaining = (
                        (
                            (args.epochs - epoch - 1) * len(train_loader)
                            + len(train_loader)
                            - iteration
                            - 1
                        )
                        * average
                        / 3600
                    )
                    record = {
                        "phase": "training",
                        "epoch": epoch,
                        "epochs": args.epochs,
                        "batch": iteration,
                        "batches_per_epoch": len(train_loader),
                        "global_step": global_step,
                        "loss": loss.item(),
                        "gradient_norm": float(norm),
                        "lr": optimizer.param_groups[0]["lr"],
                        "average_seconds_per_step": average,
                        "estimated_training_hours_remaining": remaining,
                        "losses": {key: value.item() for key, value in losses.items()},
                    }
                    print(json.dumps(record), flush=True)
                    with (run_dir / "train.jsonl").open("a") as handle:
                        handle.write(json.dumps(record) + "\n")
                    write_json(run_dir / "status.json", record)
                if args.max_steps is not None and steps_this_run >= args.max_steps:
                    if distributed:
                        dist.barrier()
                    if rank == 0:
                        unwrapped = model.module if distributed else model
                        if args.smoke_evaluate:
                            report = evaluate(
                                unwrapped,
                                validation_loader,
                                device,
                                run_dir / "smoke_evaluation",
                                epoch,
                                args.max_eval_batches,
                            )
                            print(
                                f"Smoke evaluation samples={report['samples']}",
                                flush=True,
                            )
                        write_json(
                            run_dir / "status.json",
                            {
                                "phase": "smoke_complete",
                                "steps": steps_this_run,
                                "finite_gradients": True,
                            },
                        )
                    if distributed:
                        dist.barrier()
                    return
            scheduler.step()
            if distributed:
                dist.barrier()
            if rank == 0:
                unwrapped = model.module if distributed else model
                save_checkpoint(
                    run_dir / "latest.pth.tar",
                    unwrapped,
                    optimizer,
                    scheduler,
                    epoch,
                    global_step,
                    args.backbone,
                )
                if (epoch + 1) % args.save_every == 0 or epoch == args.epochs - 1:
                    milestone = run_dir / f"epoch_{epoch:03d}.pth.tar"
                    if milestone.exists():
                        milestone.unlink()
                    os.link(run_dir / "latest.pth.tar", milestone)
                if (
                    epoch == 0
                    or (epoch + 1) % args.eval_every == 0
                    or epoch == args.epochs - 1
                ):
                    write_json(
                        run_dir / "status.json",
                        {
                            "phase": "evaluating",
                            "epoch": epoch,
                            "checkpoint": "latest.pth.tar",
                        },
                    )
                    report = evaluate(
                        unwrapped,
                        validation_loader,
                        device,
                        run_dir / "evaluation" / f"epoch_{epoch:03d}",
                        epoch,
                        args.max_eval_batches,
                        export_predictions=epoch == args.epochs - 1,
                        checkpoint=run_dir / "latest.pth.tar",
                    )
                    with (run_dir / "evaluation.jsonl").open("a") as handle:
                        handle.write(json.dumps(report) + "\n")
                    metric = (
                        report["seen"]["ADDS_cm"]
                        if report["seen"]
                        else report["all"]["ADDS_cm"]
                    )
                    if metric < best_adds:
                        best_adds = metric
                        best = run_dir / "best_seen_adds.pth.tar"
                        if best.exists():
                            best.unlink()
                        os.link(run_dir / "latest.pth.tar", best)
                write_json(
                    run_dir / "status.json",
                    {
                        "phase": "epoch_complete",
                        "epoch": epoch,
                        "epochs": args.epochs,
                        "global_step": global_step,
                        "best_seen_ADDS_cm": (
                            best_adds if np.isfinite(best_adds) else None
                        ),
                    },
                )
            if distributed:
                dist.barrier()
        if rank == 0:
            write_json(
                run_dir / "status.json",
                {
                    "phase": "complete",
                    "epochs": args.epochs,
                    "global_step": global_step,
                    "best_seen_ADDS_cm": best_adds if np.isfinite(best_adds) else None,
                },
            )
    except BaseException:
        if rank == 0:
            write_json(
                run_dir / "status.json",
                {"phase": "failed", "traceback": traceback.format_exc()},
            )
        raise
    finally:
        if distributed:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()

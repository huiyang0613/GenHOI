"""Train GenHOI on DexYCB S3 using one GPU or torchrun."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from main.config import cfg, fix_seeds
from common.runtime import load_checkpoint, to_device, seed_worker


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--run-name", default="train")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size per GPU")
    parser.add_argument(
        "--workers", type=int, default=4, help="DataLoader workers per process"
    )
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument(
        "--max-steps",
        type=int,
        help="Stop after this many optimizer steps for validation",
    )
    args = parser.parse_args()
    if (
        min(args.batch_size, args.epochs, args.save_every, args.log_every) < 1
        or args.workers < 0
    ):
        parser.error(
            "Batch size, epochs, save-every and log-every must be positive; workers must be nonnegative"
        )
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("max-steps must be positive")
    if not args.run_name or Path(args.run_name).name != args.run_name:
        parser.error("run-name must be a single directory name")
    return args


def main():
    args = parse_args()
    cfg.load(args.config)
    cfg.setup_out_dirs(args.run_name)
    distributed = "LOCAL_RANK" in os.environ
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(f"cuda:{local_rank}" if distributed else args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Training requires CUDA.")
    torch.cuda.set_device(device)
    if distributed:
        dist.init_process_group("nccl")
    rank = dist.get_rank() if distributed else 0
    fix_seeds(args.seed + rank)
    from main.model import get_model
    from data.dexycb import Dataset

    model = get_model("test" if args.resume else "train").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, cfg.lr_drop, gamma=cfg.lr_decay_gamma
    )
    start_epoch = 0
    if args.resume:
        checkpoint = load_checkpoint(model, args.resume)
        if "optimizer" not in checkpoint:
            raise ValueError(
                "Inference-only weights cannot resume training; use an original training snapshot."
            )
        names = set(dict(model.named_parameters()))
        original_order = [
            key.removeprefix("module.")
            for key in checkpoint["network"]
            if key.removeprefix("module.") in names
        ]
        if original_order != list(dict(model.named_parameters())):
            raise ValueError(
                "Optimizer parameter order differs from this model; refusing an unsafe resume."
            )
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["lr_scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        del checkpoint
    if distributed:
        model = DistributedDataParallel(
            model, device_ids=[local_rank], find_unused_parameters=True
        )
    dataset = Dataset("train")
    sampler = (
        DistributedSampler(dataset, shuffle=True, seed=args.seed)
        if distributed
        else None
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.workers,
        shuffle=sampler is None,
        drop_last=True,
        sampler=sampler,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(args.seed + rank),
        **({"prefetch_factor": 1} if args.workers else {}),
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
    writer = None
    if rank == 0:
        from torch.utils.tensorboard import SummaryWriter

        cfg.create_run_dirs()
        settings = {
            key: value for key, value in vars(cfg).items() if not key.startswith("_")
        }
        (Path(cfg.model_dir) / "config.json").write_text(
            json.dumps(settings, indent=2) + "\n"
        )
        (Path(cfg.model_dir) / "args.json").write_text(
            json.dumps(vars(args), default=str, indent=2) + "\n"
        )
        writer = SummaryWriter(cfg.tensorboard_dir)
    step = 0
    try:
        for epoch in range(start_epoch, args.epochs):
            if sampler:
                sampler.set_epoch(epoch)
            for group in optimizer.param_groups:
                group["lr"] = max(group["lr"], 1e-5)
            model.train()
            start_time = time.monotonic()
            for iteration, batch in enumerate(loader):
                inputs, targets, meta = [to_device(item, device) for item in batch]
                optimizer.zero_grad(set_to_none=True)
                output = model(
                    inputs, targets, meta, "train", epoch, iteration / len(loader)
                )
                losses = {
                    key: value.mean() * weights.get(key, 1.0)
                    for key, value in output.items()
                    if not key.endswith("_out")
                }
                loss = sum(losses.values())
                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Non-finite loss at epoch {epoch}, batch {iteration}"
                    )
                loss.backward()
                # A finite global norm checks gradients without synchronizing once per tensor.
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float("inf"), error_if_nonfinite=True
                )
                optimizer.step()
                step += 1
                if rank == 0 and (
                    iteration % args.log_every == 0 or step == args.max_steps
                ):
                    line = (
                        f"epoch={epoch}/{args.epochs} batch={iteration}/{len(loader)} "
                        f"step={step} loss={loss.item():.6f} lr={optimizer.param_groups[0]['lr']:.6g} "
                        f"elapsed={time.monotonic()-start_time:.1f}s"
                    )
                    print(line, flush=True)
                    with (Path(cfg.log_dir) / "train.log").open("a") as handle:
                        handle.write(line + "\n")
                    for name, value in losses.items():
                        writer.add_scalar(
                            f"train/{name}",
                            value.item(),
                            epoch * len(loader) + iteration,
                        )
                if args.max_steps is not None and step >= args.max_steps:
                    if rank == 0:
                        print(
                            f"Validation finished: {step} finite optimizer steps. No completed epoch checkpoint written."
                        )
                    return
            scheduler.step()
            if rank == 0 and (epoch % args.save_every == 0 or epoch == args.epochs - 1):
                unwrapped = model.module if distributed else model
                torch.save(
                    {
                        "epoch": epoch,
                        "network": unwrapped.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "lr_scheduler": scheduler.state_dict(),
                    },
                    Path(cfg.model_dir) / f"epoch_{epoch:03d}.pth.tar",
                )
    finally:
        if writer:
            writer.close()
        if distributed:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()

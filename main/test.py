"""Evaluate the released GenHOI checkpoint on DexYCB S3."""

import argparse
import json
import os
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from main.config import cfg, fix_seeds
from common.runtime import (
    load_checkpoint,
    to_device,
    seed_worker,
    concatenate_poses,
    collect_object_poses,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", "--ckpt_path", required=True, type=Path)
    parser.add_argument(
        "--config", type=Path, help="JSON file containing dataset/asset paths"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/evaluation"))
    parser.add_argument(
        "--object-only",
        action="store_true",
        help="Skip hand metrics when recomputing object scores",
    )
    parser.add_argument(
        "--grasp-labels",
        type=Path,
        help="GT grasp dictionary; defaults to DexYCB/grasp_s3_merge.npy when present",
    )
    parser.add_argument(
        "--require-grasp-labels",
        action="store_true",
        help="Fail if UniHOPE GT-grasp evaluation is unavailable",
    )
    parser.add_argument(
        "--max-batches", type=int, help="Limit evaluation for a smoke test"
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify strict checkpoint loading without opening the dataset",
    )
    args = parser.parse_args()
    if (
        args.batch_size < 1
        or args.workers < 0
        or (args.max_batches is not None and args.max_batches < 1)
    ):
        parser.error(
            "batch-size/max-batches must be positive; workers must be nonnegative"
        )
    return args


def main():
    args = parse_args()
    cfg.load(args.config)
    fix_seeds(args.seed)
    from main.model import get_model

    model = get_model("test")
    checkpoint = load_checkpoint(model, args.checkpoint)
    epoch = checkpoint.get("epoch")
    del checkpoint
    if args.check_only:
        return
    distributed = "LOCAL_RANK" in os.environ
    device = torch.device(
        f"cuda:{os.environ['LOCAL_RANK']}" if distributed else args.device
    )
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Evaluation requires a CUDA device.")
    torch.cuda.set_device(device)
    if distributed:
        dist.init_process_group("nccl")
    rank = dist.get_rank() if distributed else 0
    world_size = dist.get_world_size() if distributed else 1
    model = model.to(device).eval()

    from data.dexycb import Dataset
    from data.dataset_util import prepare_model_template, get_radius
    from common.metrics import eval_batched_obj_direct, eval_hand_joint, rigid_align
    from common.eval_util import EvalUtil, calculate_fscore
    from common.object_metrics import save_poses, evaluate_pose_file
    from data.dex_ycb_util import _YCB_CLASSES

    dataset = Dataset("evaluation")
    total_available = len(dataset)
    if args.max_batches:
        dataset = Subset(
            dataset, range(min(total_available, args.max_batches * args.batch_size))
        )
    if distributed:
        dataset = Subset(dataset, range(rank, len(dataset), world_size))
    if not len(dataset):
        raise ValueError("The evaluation split is empty.")
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.workers,
        shuffle=False,
        pin_memory=True,
        generator=torch.Generator().manual_seed(args.seed),
        worker_init_fn=seed_worker,
    )
    templates, names = prepare_model_template(cfg.simple_object_models_dir)
    radius = torch.tensor(get_radius(templates))
    mesh_eval, aligned_eval = EvalUtil(778), EvalUtil(778)
    f_scores, aligned_f_scores = [], []
    totals = {
        key: 0.0
        for key in ("ADDS_error", "mano_mje", "mano_pamje", "OCE_error", "MCE_error")
    }
    count = 0
    pose_batches = []
    seen_sample_ids = set()
    shard_dir = args.output_dir / "pose_shards" / f"rank_{rank:03d}"
    with torch.no_grad():
        for batch in tqdm(loader, desc="DexYCB S3", disable=rank != 0):
            inputs, targets, meta = [to_device(item, device) for item in batch]
            model_out = model(inputs, targets, meta, "eval")
            out = {
                key[:-4]: value
                for key, value in model_out.items()
                if key.endswith("_out")
            }
            for key in ("obj_rot", "obj_trans", "mano_joints", "mano_mesh"):
                if not torch.isfinite(out[key]).all():
                    raise RuntimeError(f"Non-finite predictions: {key}")
            poses = collect_object_poses(model_out, targets, meta, _YCB_CLASSES)
            sample_ids = poses["sample_names"].tolist()
            if len(set(sample_ids)) != len(sample_ids) or seen_sample_ids.intersection(
                sample_ids
            ):
                raise ValueError(
                    "Repeated evaluation sample IDs; the loader must preserve each requested frame"
                )
            seen_sample_ids.update(sample_ids)
            pose_batches.append(poses)
            if len(pose_batches) % 100 == 0:
                save_poses(
                    shard_dir / f"chunk_{len(pose_batches) // 100:04d}.npz",
                    concatenate_poses(pose_batches[-100:]),
                    {
                        "checkpoint": str(args.checkpoint.resolve()),
                        "epoch": epoch,
                        "rank": rank,
                        "seed": args.seed,
                        "partial": True,
                    },
                )
            if args.object_only:
                count += len(meta["obj_cls"])
                continue
            adds, mce, oce, _, n = eval_batched_obj_direct(
                out, targets, meta, templates, radius, names
            )
            mje, pamje = eval_hand_joint(out["mano_joints"], out["mano_joints_gt"])
            for key, value in zip(totals, (adds, mje, pamje, oce, mce)):
                totals[key] += float(value) * n * 100.0
            count += n
            pred = out["mano_mesh"].cpu().numpy()
            gt = out["mano_mesh_gt"].cpu().numpy()
            for predicted, truth in zip(pred, gt):
                aligned = rigid_align(predicted, truth)
                visible = np.ones(778)
                mesh_eval.feed(truth, visible, predicted)
                aligned_eval.feed(truth, visible, aligned)
                f_scores.append(
                    [calculate_fscore(truth, predicted, t)[0] for t in (0.005, 0.015)]
                )
                aligned_f_scores.append(
                    [calculate_fscore(truth, aligned, t)[0] for t in (0.005, 0.015)]
                )
    remainder = len(pose_batches) % 100
    if remainder:
        save_poses(
            shard_dir / f"chunk_{len(pose_batches) // 100 + 1:04d}.npz",
            concatenate_poses(pose_batches[-remainder:]),
            {
                "checkpoint": str(args.checkpoint.resolve()),
                "epoch": epoch,
                "rank": rank,
                "seed": args.seed,
                "partial": True,
            },
        )
    f_sums = (
        np.concatenate(
            (np.asarray(f_scores).sum(axis=0), np.asarray(aligned_f_scores).sum(axis=0))
        )
        if f_scores
        else np.zeros(4)
    )
    if distributed:
        state = np.concatenate(
            (
                list(totals.values()),
                [count],
                mesh_eval.state(),
                aligned_eval.state(),
                f_sums,
            )
        )
        state = torch.tensor(state, dtype=torch.float64, device=device)
        dist.all_reduce(state)
        state = state.cpu().numpy()
        totals = dict(zip(totals, state[:5]))
        count = int(state[5])
        mesh_eval.load_state(state[6:108])
        aligned_eval.load_state(state[108:210])
        f_sums = state[210:214]
    pose_data = concatenate_poses(pose_batches)
    if distributed:
        gathered = [None] * world_size if rank == 0 else None
        dist.gather_object(pose_data, gathered, dst=0)
        if rank == 0:
            pose_data = concatenate_poses(gathered)
    if rank != 0:
        return
    metrics = (
        {}
        if args.object_only
        else {key: value / count for key, value in totals.items()}
    )
    evaluators = (
        ()
        if args.object_only
        else (("mesh", mesh_eval), ("mesh_aligned", aligned_eval))
    )
    for prefix, evaluator in evaluators:
        mean, _, auc, _, _ = evaluator.get_measures(0.0, 0.05, 100)
        metrics[f"{prefix}_mean_cm"] = float(mean * 100)
        metrics[f"{prefix}_auc"] = float(auc)
    for index, threshold in enumerate(() if args.object_only else (5, 15)):
        metrics[f"F@{threshold}mm"] = float(f_sums[index] / count)
        metrics[f"F_aligned@{threshold}mm"] = float(f_sums[index + 2] / count)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    poses_path = args.output_dir / "object_poses.npz"
    save_poses(
        poses_path,
        pose_data,
        {
            "checkpoint": str(args.checkpoint.resolve()),
            "epoch": epoch,
            "dataset": "dexycb",
            "split": "s3",
            "split_protocol": cfg.split_protocol,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "workers": args.workers,
            "world_size": world_size,
            "available_samples": total_available,
            "partial": count < total_available,
            "frame": "original camera frame; left-hand reflection undone for both poses",
            "translation_unit": "m",
            "evaluation_sdf": "auxiliary placeholders; poses infer points from the image, without GT SDF frame replacement",
        },
    )
    grasp_labels = args.grasp_labels
    default_labels = Path(cfg.dexycb_data_dir) / "grasp_s3_merge.npy"
    if grasp_labels is None and default_labels.exists():
        grasp_labels = default_labels
    object_report = evaluate_pose_file(
        poses_path,
        Path(cfg.dexycb_data_dir) / "models",
        "dexycb",
        args.output_dir,
        grasp_labels=grasp_labels,
        require_grasp_labels=args.require_grasp_labels,
    )
    report = {
        "checkpoint": str(args.checkpoint.resolve()),
        "epoch": epoch,
        "split": "s3",
        "split_protocol": cfg.split_protocol,
        "samples": count,
        "available_samples": total_available,
        "partial": count < total_available,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "world_size": world_size,
        "distance_unit": "cm",
        "metrics": metrics,
        "object_pose": object_report,
    }
    (args.output_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [f"samples: {count}/{total_available}"] + [
        f"{key}: {value:.6f}" for key, value in metrics.items()
    ]
    for scope, groups in object_report["scores"].items():
        score = groups["all"]["weighted"]
        if score["metrics"] is not None:
            lines.append(
                f"{scope} ADD-0.5D (%): {score['metrics']['ADD-0.5D_percent']:.6f} ({score['samples']} frames)"
            )
    if "gt" not in object_report["scores"]:
        lines.append(
            "GT grasp score unavailable: supply --grasp-labels for the UniHOPE protocol."
        )
    (args.output_dir / "results.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    try:
        main()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()

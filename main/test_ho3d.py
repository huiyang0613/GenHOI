"""Evaluate GenHOI HO3Dv2 checkpoints using the shared, maintained source."""

import argparse
import os
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from main.config import cfg, fix_seeds
from main.ho3d_evaluation import evaluate, loader_for, write_json
from common.runtime import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--backbone", choices=("dinov2", "resnet50"), default="dinov2")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--grasp-labels", type=Path)
    parser.add_argument("--require-grasp-labels", action="store_true")
    parser.add_argument(
        "--export-mano",
        action="store_true",
        help="Write HO3D server-format hand predictions",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify strict weight loading without dataset inference",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/evaluation/ho3d")
    )
    args = parser.parse_args()
    if (
        args.batch_size < 1
        or args.workers < 0
        or (args.max_batches is not None and args.max_batches < 1)
    ):
        parser.error(
            "Batch size and batch limit must be positive; workers must be nonnegative"
        )
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        parser.error("HO3D evaluation uses one process; select a single CUDA device")
    cfg.load(args.config, dataset="ho3d")
    fix_seeds(args.seed)
    from main.model_ho3d import get_model
    from data.ho3d import HO3DDataset

    model = get_model("test", backbone=args.backbone)
    checkpoint = load_checkpoint(model, args.checkpoint)
    epoch = checkpoint.get("epoch")
    del checkpoint
    if args.check_only:
        return
    if (
        args.require_grasp_labels
        and not Path(args.grasp_labels or cfg.ho3d_grasp_labels).is_file()
    ):
        raise FileNotFoundError(
            "GT grasp labels are required; configure ho3d_grasp_labels or supply --grasp-labels"
        )
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("HO3D evaluation requires CUDA")
    torch.cuda.set_device(device)
    model = model.to(device).eval()
    loader = loader_for(
        HO3DDataset("evaluation"), args.batch_size, args.workers, seed=args.seed
    )
    report = evaluate(
        model,
        loader,
        device,
        args.output_dir,
        epoch,
        args.max_batches,
        export_predictions=args.export_mano,
        grasp_labels=args.grasp_labels,
        require_grasp_labels=args.require_grasp_labels,
        seed=args.seed,
        checkpoint=args.checkpoint,
    )
    report["checkpoint"] = str(args.checkpoint.resolve())
    report["backbone"] = args.backbone
    write_json(args.output_dir / "results.json", report)
    for scope, groups in report["object_pose"]["scores"].items():
        for group, values in groups.items():
            weighted = values["weighted"]
            print(scope, group, weighted["samples"], weighted["metrics"], flush=True)


if __name__ == "__main__":
    main()

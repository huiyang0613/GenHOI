"""Shared HO3Dv2 evaluation and deterministic data-loader helpers."""

import gzip
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from main.config import cfg
from common.runtime import (
    to_device,
    seed_worker,
    evaluation_randomness,
    collect_object_poses,
    concatenate_poses,
)
from common.object_metrics import save_poses, evaluate_pose_file
from data.dataset_util import prepare_model_template
from data.ho3d import CV, JOINTS_MANO_TO_SIMPLE
from manopth.manopth.rodrigues_layer import batch_rodrigues


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, allow_nan=False, default=str) + "\n"
    )
    temporary.replace(path)


def loader_for(dataset, batch_size, workers, sampler=None, seed=42, training=False):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=workers,
        shuffle=training and sampler is None,
        sampler=sampler,
        drop_last=training,
        pin_memory=True,
        persistent_workers=workers > 0,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed),
        **(
            {"prefetch_factor": 1, "multiprocessing_context": "spawn"}
            if workers
            else {}
        ),
    )


def evaluate(
    model,
    loader,
    device,
    output_dir,
    epoch,
    max_batches=None,
    export_predictions=False,
    grasp_labels=None,
    require_grasp_labels=False,
    seed=42,
    checkpoint=None,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    templates, names = prepare_model_template(cfg.simple_object_models_dir)
    meshes = {
        name: templates[index - 1]["verts"].to(device) for index, name in names.items()
    }
    statistics = {}
    joints_list, vertices_list = [], []
    pose_batches = []
    seen_sample_ids = set()
    model.eval()
    with evaluation_randomness(device, seed=seed), torch.no_grad():
        for iteration, batch in enumerate(loader):
            if max_batches is not None and iteration >= max_batches:
                break
            inputs, targets, meta = [to_device(value, device) for value in batch]
            sample_ids = list(meta["sample_name"])
            if len(set(sample_ids)) != len(sample_ids) or seen_sample_ids.intersection(
                sample_ids
            ):
                raise ValueError("Duplicate HO3D evaluation sample IDs")
            seen_sample_ids.update(sample_ids)
            output = model(inputs, targets, meta, "eval")
            pose_batches.append(collect_object_poses(output, targets, meta))
            if len(pose_batches) % 100 == 0:
                save_poses(
                    output_dir
                    / "pose_shards"
                    / f"chunk_{len(pose_batches)//100:04d}.npz",
                    concatenate_poses(pose_batches[-100:]),
                    {"epoch": epoch, "partial": True},
                )
            for key in [
                "mano_joints_out",
                "mano_mesh_out",
                "obj_rot_out",
                "obj_trans_out",
            ]:
                if not torch.isfinite(output[key]).all():
                    raise RuntimeError(f"Non-finite evaluation output: {key}")
            rotations = output["obj_rot_out"].mean(1)
            translations = output["obj_trans_out"].mean(1)
            vertices = torch.stack([meshes[name] for name in meta["obj_name"]])
            predicted = (
                torch.bmm(
                    vertices, batch_rodrigues(rotations).view(-1, 3, 3).transpose(1, 2)
                )
                + translations[:, None]
            )
            truth = (
                torch.bmm(
                    vertices,
                    batch_rodrigues(targets["obj_rot"]).view(-1, 3, 3).transpose(1, 2),
                )
                + targets["rel_obj_trans"][:, None]
            )
            adds = (
                torch.cdist(
                    predicted, truth, compute_mode="donot_use_mm_for_euclid_dist"
                )
                .min(dim=2)
                .values.mean(1)
            )
            mme = torch.linalg.vector_norm(predicted - truth, dim=-1).mean(1)
            translation_error = torch.linalg.vector_norm(
                translations - targets["rel_obj_trans"], dim=-1
            )
            values = (
                torch.stack([adds, mme, translation_error], dim=1).cpu().numpy() * 100
            )
            for name, value in zip(meta["obj_name"], values):
                entry = statistics.setdefault(
                    name, {"samples": 0, "sum_cm": np.zeros(3)}
                )
                entry["samples"] += 1
                entry["sum_cm"] += value
            if export_predictions:
                joint = (
                    output["mano_joints_out"].cpu().numpy()
                    + meta["mano_root"].cpu().numpy()[:, None]
                )
                mesh = (
                    output["mano_mesh_out"].cpu().numpy()
                    + meta["mano_root"].cpu().numpy()[:, None]
                )
                joints_list.extend(
                    (joint @ CV)[:, np.argsort(JOINTS_MANO_TO_SIMPLE)].tolist()
                )
                vertices_list.extend((mesh @ CV).tolist())
            if iteration % 200 == 0:
                print(f"eval epoch={epoch} batch={iteration}/{len(loader)}", flush=True)
    summary = {
        "epoch": epoch,
        "dataset": "HO3D_v2",
        "split_protocol": cfg.split_protocol,
        "samples": sum(value["samples"] for value in statistics.values()),
        "available_samples": len(loader.dataset),
        "hand_accuracy": None,
        "hand_accuracy_reason": "Configured evaluation metadata supplies only wrist/root; full hand scores require complete GT or official evaluation.",
        "seed": seed,
        "image_masks": "8 random 16x16 patches, as in the DexYCB release",
        "objects": {},
    }
    for name, entry in statistics.items():
        mean = entry["sum_cm"] / entry["samples"]
        summary["objects"][name] = dict(
            samples=entry["samples"],
            ADDS_cm=float(mean[0]),
            MME_cm=float(mean[1]),
            translation_cm=float(mean[2]),
        )
    for label, selected in [
        ("all", list(statistics)),
        ("seen", [name for name in statistics if name != "019_pitcher_base"]),
        ("unseen", [name for name in statistics if name == "019_pitcher_base"]),
    ]:
        n = sum(statistics[name]["samples"] for name in selected)
        total = sum((statistics[name]["sum_cm"] for name in selected), np.zeros(3))
        summary[label] = (
            dict(
                samples=n,
                ADDS_cm=float(total[0] / n),
                MME_cm=float(total[1] / n),
                translation_cm=float(total[2] / n),
            )
            if n
            else None
        )
    summary["partial"] = summary["samples"] < summary["available_samples"]
    if export_predictions:
        with gzip.open(
            output_dir / "pred_mano.json.gz", "wt", compresslevel=3
        ) as handle:
            json.dump([joints_list, vertices_list], handle)
        summary["predictions"] = "pred_mano.json.gz"
    if not pose_batches:
        raise ValueError("The HO3D evaluation split is empty")
    poses_path = output_dir / "object_poses.npz"
    save_poses(
        poses_path,
        concatenate_poses(pose_batches),
        {
            "dataset": "ho3d",
            "split_protocol": cfg.split_protocol,
            "epoch": epoch,
            "seed": seed,
            "batch_size": loader.batch_size,
            "workers": loader.num_workers,
            "available_samples": len(loader.dataset),
            "partial": summary["partial"],
            "translation_unit": "m",
            "frame": "OpenCV camera frame",
            "checkpoint": (
                str(Path(checkpoint).resolve()) if checkpoint is not None else None
            ),
        },
    )
    if grasp_labels is None and Path(cfg.ho3d_grasp_labels).is_file():
        grasp_labels = cfg.ho3d_grasp_labels
    summary["object_pose"] = evaluate_pose_file(
        poses_path,
        cfg.object_models_dir,
        "ho3d",
        output_dir,
        grasp_labels=grasp_labels,
        require_grasp_labels=require_grasp_labels,
    )
    summary["selection_metric"] = (
        "seen ADDS_cm on all frames, using the original 1000-vertex templates"
    )
    write_json(output_dir / "results.json", summary)
    print(
        "Evaluation: "
        + json.dumps(
            {key: summary[key] for key in ["epoch", "samples", "seen", "all"]}
        ),
        flush=True,
    )
    return summary

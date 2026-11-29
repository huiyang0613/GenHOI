"""Shared checkpoint and device helpers for training and evaluation."""

from pathlib import Path
from contextlib import contextmanager
import random

import numpy as np
import torch


def to_device(value, device):
    if torch.is_tensor(value):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {key: to_device(item, device) for key, item in value.items()}
    return value


def load_checkpoint(model, path):
    """Accept both original DDP snapshots and exported inference weights."""
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    network = checkpoint.get("network", checkpoint)
    state = {key.removeprefix("module."): value for key, value in network.items()}
    model.load_state_dict(state, strict=True)
    print(
        f"Strict checkpoint load: {len(state)} tensors, epoch {checkpoint.get('epoch', 'unknown')}"
    )
    return checkpoint


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


@contextmanager
def evaluation_randomness(device, seed=42):
    """Use a fixed evaluation stream without advancing the training RNG."""
    numpy_state, random_state = np.random.get_state(), random.getstate()
    try:
        devices = [device] if torch.device(device).type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            yield
    finally:
        np.random.set_state(numpy_state)
        random.setstate(random_state)


def concatenate_poses(batches):
    return {
        key: np.concatenate([batch[key] for batch in batches]) for key in batches[0]
    }


def collect_object_poses(output, targets, meta, class_names=None):
    """Store DexYCB/HO3D object poses in a common, absolute camera frame."""
    from manopth.manopth.rodrigues_layer import batch_rodrigues

    rotations = batch_rodrigues(output["obj_rot_out"].detach().mean(1)).reshape(
        -1, 3, 3
    )
    truth_rotations = batch_rodrigues(targets["obj_rot"]).reshape(-1, 3, 3)
    translations = output["obj_trans_out"].detach().mean(1) + meta["obj_center_cam"]
    truth_translations = targets["rel_obj_trans"] + meta["obj_center_cam"]
    if "do_flip" in meta:
        signs = torch.ones_like(translations)
        signs[:, 0] = torch.where(meta["do_flip"], -1.0, 1.0)
        rotations = rotations * signs[:, :, None] * signs[:, None, :]
        truth_rotations = truth_rotations * signs[:, :, None] * signs[:, None, :]
        translations = translations * signs
        truth_translations = truth_translations * signs
    names = meta.get("obj_name")
    if names is None:
        names = [class_names[int(i)] for i in meta["obj_cls"].cpu().tolist()]
    return {
        "sample_names": np.asarray(meta["sample_name"]),
        "object_names": np.asarray(names),
        "pred_rot": rotations.cpu().numpy(),
        "pred_trans": translations.cpu().numpy(),
        "gt_rot": truth_rotations.cpu().numpy(),
        "gt_trans": truth_translations.cpu().numpy(),
    }

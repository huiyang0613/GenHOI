"""Object pose evaluation following UniHOPE's ADD(-S) protocol.

Independent implementation; the pinned reference and protocol are documented in
README.md, under Object pose metrics. All geometry entering this module is in meters.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REFERENCE = (
    "https://github.com/JoyboyWang/UniHOPE_Pytorch/blob/"
    "4978b7db667288d697e8e00d8527b5fd637b6d5f/common/utils/metric.py"
)
DEXYCB_SYMMETRIC = frozenset(
    ("024_bowl", "036_wood_block", "052_extra_large_clamp", "061_foam_brick")
)
POSE_FIELDS = ("pred_rot", "pred_trans", "gt_rot", "gt_trans")
POSE_KEYS = frozenset(POSE_FIELDS) | {
    "sample_names",
    "object_names",
    "gt_grasping",
    "pred_grasping",
}


def canonical_diameter(vertices):
    """UniHOPE diameter: the canonical (unposed) model AABB diagonal."""
    vertices = np.asarray(vertices, dtype=np.float64)
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or not len(vertices)
        or not np.isfinite(vertices).all()
    ):
        raise ValueError("A model must contain finite Nx3 vertices")
    diameter = float(np.linalg.norm(np.ptp(vertices, axis=0)))
    if diameter <= 0:
        raise ValueError("Object diameter must be positive")
    return diameter


def rotation_valid(rotation):
    rotation = np.asarray(rotation)
    return bool(
        np.isfinite(rotation).all()
        and np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4, rtol=0)
        and np.isclose(np.linalg.det(rotation), 1, atol=1e-4, rtol=0)
    )


def pose_errors(vertices, pred_rot, pred_trans, gt_rot, gt_trans, tree=None):
    """Return corresponding-point ADD and predicted-to-GT nearest-neighbor ADD-S.

    Querying in the GT object frame preserves Euclidean distances and lets the
    canonical-model KD-tree be reused, without allocating an NxN distance matrix.
    Invalid predictions count as failures; invalid ground truth is an input error.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    if not rotation_valid(gt_rot) or not np.isfinite(gt_trans).all():
        raise ValueError("Invalid ground-truth pose")
    if not rotation_valid(pred_rot) or not np.isfinite(pred_trans).all():
        return float("inf"), float("inf")
    predicted = vertices @ np.asarray(pred_rot).T + pred_trans
    truth = vertices @ np.asarray(gt_rot).T + gt_trans
    add = float(np.linalg.norm(predicted - truth, axis=1).mean())
    in_gt_frame = (predicted - gt_trans) @ gt_rot
    tree = tree if tree is not None else cKDTree(vertices)
    adds = float(tree.query(in_gt_frame, k=1, workers=1)[0].mean())
    return add, adds


def _binary_labels(values, count, name):
    values = np.asarray(values)
    if values.shape != (count,) or not np.isin(values, (0, 1)).all():
        raise ValueError(f"{name} must contain one binary label per sample")
    return values.astype(bool)


def validate_poses(poses):
    required = set(POSE_FIELDS) | {"object_names", "sample_names"}
    if not required.issubset(poses):
        raise ValueError(f"Missing pose fields: {sorted(required - set(poses))}")
    count = len(poses["sample_names"])
    if count == 0:
        raise ValueError("Cannot evaluate an empty pose archive")
    for key in ("sample_names", "object_names"):
        if np.asarray(poses[key]).shape != (count,):
            raise ValueError(f"{key} must be a one-dimensional string array")
        if np.asarray(poses[key]).dtype.kind not in "US":
            raise ValueError(f"{key} must be strings, without pickle/object arrays")
    if len(set(poses["sample_names"].tolist())) != count:
        raise ValueError("Duplicate sample IDs; distributed evaluation must not pad")
    for key in POSE_FIELDS:
        expected = (count, 3, 3) if key.endswith("rot") else (count, 3)
        if np.asarray(poses[key]).shape != expected:
            raise ValueError(f"{key} must have shape {expected}")
    for key in ("gt_grasping", "pred_grasping"):
        if key in poses:
            _binary_labels(poses[key], count, key)
    return count


def save_poses(path, poses, metadata=None):
    """Portable, pickle-free pose archive; translations share one camera frame."""
    poses = {key: np.asarray(value) for key, value in poses.items()}
    validate_poses(poses)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        **poses,
        metadata_json=np.asarray(json.dumps(metadata or {}, allow_nan=False)),
    )


def load_poses(path):
    with np.load(path, allow_pickle=False) as archive:
        poses = {key: archive[key] for key in archive.files if key in POSE_KEYS}
        metadata = (
            json.loads(str(archive["metadata_json"]))
            if "metadata_json" in archive
            else {}
        )
    validate_poses(poses)
    return poses, metadata


def attach_grasp_labels(poses, path):
    """Load UniHOPE's trusted local .npy dictionary, failing on missing IDs."""
    labels = np.load(path, allow_pickle=True).item()
    missing = [name for name in poses["sample_names"] if name not in labels]
    if missing:
        raise ValueError(
            f"Missing GT grasp labels for {len(missing)} samples: {missing[:3]}"
        )
    values = _binary_labels(
        [labels[name] for name in poses["sample_names"]],
        len(poses["sample_names"]),
        "gt_grasping",
    )
    if "gt_grasping" in poses and not np.array_equal(poses["gt_grasping"], values):
        raise ValueError("Archive and supplied GT grasp labels disagree")
    poses["gt_grasping"] = values


def _stats(errors, adds, selected_errors, diameters, mask, thresholds):
    count = int(mask.sum())
    if count == 0:
        return {"samples": 0, "invalid_predictions": 0, "metrics": None}
    metrics = {}
    # Preserve the protocol-selected score, and explicitly report both raw
    # distance definitions so a formula change cannot masquerade as a model gain.
    for label, distances in (
        ("ADD", selected_errors[mask]),
        ("ADD_raw", errors[mask]),
        ("ADDS", adds[mask]),
    ):
        for threshold in thresholds:
            hits = int(np.count_nonzero(distances <= threshold * diameters[mask]))
            metrics[f"{label}-{threshold:g}D_hits"] = hits
            metrics[f"{label}-{threshold:g}D_percent"] = 100.0 * hits / count
        # Exact normalized integral of the empirical success curve on [0, 0.5D].
        ratios = distances / diameters[mask]
        metrics[f"{label}_AUC_0_to_0.5D_percent"] = float(
            100 * np.maximum(1 - ratios / 0.5, 0).mean()
        )
    finite = np.isfinite(selected_errors[mask])
    # A failed prediction has no finite mean distance; do not silently drop it.
    metrics["ADD_mean_cm"] = float(errors[mask].mean() * 100) if finite.all() else None
    metrics["ADDS_mean_cm"] = float(adds[mask].mean() * 100) if finite.all() else None
    metrics["symmetry_aware_ADD_mean_cm"] = (
        float(selected_errors[mask].mean() * 100) if finite.all() else None
    )
    return {
        "samples": count,
        "invalid_predictions": int((~finite).sum()),
        "metrics": metrics,
        "success_curve_percent": [
            float(100 * np.mean(selected_errors[mask] <= t * diameters[mask]))
            for t in np.linspace(0, 0.5, 101)
        ],
    }


def summarize_errors(
    object_names,
    errors,
    adds,
    diameters,
    dataset,
    gt_grasping=None,
    pred_grasping=None,
    thresholds=(0.1, 0.5),
):
    """Per-object, frame-weighted and macro scores, retaining all denominators."""
    if dataset not in ("dexycb", "ho3d"):
        raise ValueError("dataset must be dexycb or ho3d")
    thresholds = tuple(float(t) for t in thresholds)
    if not thresholds or any(not np.isfinite(t) or t <= 0 for t in thresholds):
        raise ValueError("Threshold fractions must be finite and positive")
    object_names = np.asarray(object_names)
    errors, adds, diameters = [
        np.asarray(v, dtype=float) for v in (errors, adds, diameters)
    ]
    n = len(object_names)
    if any(v.shape != (n,) for v in (errors, adds, diameters)):
        raise ValueError("Each error/diameter must have one value per sample")
    if not np.isfinite(diameters).all() or np.any(diameters <= 0):
        raise ValueError("Diameters must be finite and positive")
    if np.any(errors < 0) or np.any(adds < 0):
        raise ValueError("Distances cannot be negative")
    errors, adds = np.where(np.isfinite(errors), errors, np.inf), np.where(
        np.isfinite(adds), adds, np.inf
    )
    # Match UniHOPE exactly: its symmetry list uses numeric DexYCB IDs only;
    # HO3D string object names take the corresponding-point ADD branch.
    symmetric = (
        np.isin(object_names, list(DEXYCB_SYMMETRIC))
        if dataset == "dexycb"
        else np.zeros(n, dtype=bool)
    )
    selected_errors = np.where(symmetric, adds, errors)
    scopes = {"all": np.ones(n, dtype=bool)}
    if gt_grasping is not None:
        scopes["gt"] = _binary_labels(gt_grasping, n, "gt_grasping")
    if pred_grasping is not None:
        if gt_grasping is None:
            raise ValueError("pred-gt evaluation requires GT grasp labels")
        scopes["pred-gt"] = scopes["gt"] & _binary_labels(
            pred_grasping, n, "pred_grasping"
        )
    groups = {"all": np.ones(n, dtype=bool)}
    if dataset == "ho3d":
        groups.update(
            seen=object_names != "019_pitcher_base",
            unseen=object_names == "019_pitcher_base",
        )
    result = {}
    for scope, scope_mask in scopes.items():
        result[scope] = {}
        for group, group_mask in groups.items():
            mask = scope_mask & group_mask
            objects = {}
            for name in sorted(set(object_names[group_mask].tolist())):
                objects[name] = _stats(
                    errors,
                    adds,
                    selected_errors,
                    diameters,
                    mask & (object_names == name),
                    thresholds,
                )
            weighted = _stats(
                errors, adds, selected_errors, diameters, mask, thresholds
            )
            valid = [value["metrics"] for value in objects.values() if value["samples"]]
            macro = (
                {
                    key: float(np.mean([value[key] for value in valid]))
                    for key in weighted.get("metrics", {}) or {}
                    if key.endswith("_percent")
                }
                if valid
                else None
            )
            result[scope][group] = {
                "weighted": weighted,
                "macro_percent": macro,
                "objects": objects,
            }
    return result


def evaluate_poses(poses, models_dir, dataset, thresholds=(0.1, 0.5)):
    count = validate_poses(poses)
    models_dir = Path(models_dir)
    errors, adds, diameters = np.empty(count), np.empty(count), np.empty(count)
    models = {}
    for name in sorted(set(poses["object_names"].tolist())):
        if Path(name).name != name or name in (".", ".."):
            raise ValueError(f"Invalid object model name: {name}")
        path = models_dir / name / "points.xyz"
        vertices = np.loadtxt(path, dtype=np.float64)
        diameter = canonical_diameter(vertices)
        tree = cKDTree(vertices)
        models[name] = {
            "vertices": len(vertices),
            "diameter_m": diameter,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "distance_for_success": (
                "ADD-S" if dataset == "dexycb" and name in DEXYCB_SYMMETRIC else "ADD"
            ),
        }
        indices = np.flatnonzero(poses["object_names"] == name)
        for i in indices:
            errors[i], adds[i] = pose_errors(
                vertices,
                poses["pred_rot"][i],
                poses["pred_trans"][i],
                poses["gt_rot"][i],
                poses["gt_trans"][i],
                tree,
            )
            diameters[i] = diameter
    scores = summarize_errors(
        poses["object_names"],
        errors,
        adds,
        diameters,
        dataset,
        poses.get("gt_grasping"),
        poses.get("pred_grasping"),
        thresholds,
    )
    report = {
        "dataset": dataset,
        "samples": count,
        "protocol": {
            "reference": REFERENCE,
            "geometry_unit": "m",
            "score_unit": "percent",
            "diameter": "canonical model AABB diagonal, before pose transformation",
            "vertices": "all points.xyz vertices; no random subsampling",
            "success_rule": "error <= fraction * diameter",
            "threshold_fractions": list(thresholds),
            "symmetric_objects": (
                sorted(DEXYCB_SYMMETRIC) if dataset == "dexycb" else []
            ),
            "symmetry_policy": "UniHOPE numeric-ID policy: DexYCB IDs 13/16/20/21 use ADD-S; HO3D uses ADD",
            "additional_success_fields": "ADD_raw uses corresponding-point ADD for every object; ADDS uses nearest-neighbor ADD-S for every object, independently of the selected symmetry policy",
            "weighted": "sum hits / sum evaluated frames (UniHOPE average)",
            "macro": "unweighted mean of per-object percentages over nonempty objects",
            "auc": "separate exact normalized integral of success curve over [0, 0.5D]",
            "curve_threshold_fractions": np.linspace(0, 0.5, 101).tolist(),
            "gt_grasp_labels_available": "gt_grasping" in poses,
        },
        "models": models,
        "scores": scores,
    }
    return report, {
        "ADD_error_m": errors,
        "ADDS_error_m": adds,
        "diameter_m": diameters,
    }


def evaluate_pose_file(
    path,
    models_dir,
    dataset,
    output_dir=None,
    grasp_labels=None,
    thresholds=(0.1, 0.5),
    require_grasp_labels=False,
):
    poses, metadata = load_poses(path)
    if grasp_labels is not None:
        attach_grasp_labels(poses, grasp_labels)
    if require_grasp_labels and "gt_grasping" not in poses:
        raise ValueError("GT evaluation requires grasp labels; supply --grasp-labels")
    report, errors = evaluate_poses(poses, models_dir, dataset, thresholds)
    report["prediction_metadata"] = metadata
    if grasp_labels is not None:
        report["grasp_labels_sha256"] = hashlib.sha256(
            Path(grasp_labels).read_bytes()
        ).hexdigest()
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "object_results.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        np.savez_compressed(
            output_dir / "object_errors.npz",
            **poses,
            **errors,
            metadata_json=np.asarray(json.dumps(metadata, allow_nan=False)),
        )
    return report

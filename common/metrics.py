# ------------------------------------------------------------------------------
# Copyright (c) Microsoft
# Licensed under the MIT License.
# Modified from HFL-Net, AlignSDF and DenseMutualAttention
# ------------------------------------------------------------------------------

import numpy as np
import torch
from manopth.manopth.rodrigues_layer import batch_rodrigues


def compute_obj_metrics_dexycb_s(pred_meshes, target_meshes):
    """
    pred_meshes: B x N x 3
    target_meshes: B x N x 3
    """
    (B, N, _) = pred_meshes.shape
    dis = torch.cdist(
        pred_meshes, target_meshes, compute_mode="donot_use_mm_for_euclid_dist"
    )
    add_bias = torch.mean(torch.min(dis, dim=2)[0], dim=1)
    add_bias = add_bias.detach().cpu()
    corner_indexes = torch.tensor(
        [[0, 1, 0, 0, 1, 0, 1, 1], [0, 0, 1, 0, 1, 1, 0, 1], [0, 0, 0, 1, 0, 1, 1, 1]]
    ).to(pred_meshes.device)
    target_mm = torch.stack(
        [torch.min(target_meshes, dim=1)[0], torch.max(target_meshes, dim=1)[0]], dim=2
    )
    target_bboxes = torch.stack(
        [
            target_mm[:, 0, corner_indexes[0]],
            target_mm[:, 1, corner_indexes[1]],
            target_mm[:, 2, corner_indexes[2]],
        ],
        dim=2,
    )
    pred_mm = torch.stack(
        [torch.min(pred_meshes, dim=1)[0], torch.max(pred_meshes, dim=1)[0]], dim=2
    )
    pred_bboxes = torch.stack(
        [
            pred_mm[:, 0, corner_indexes[0]],
            pred_mm[:, 1, corner_indexes[1]],
            pred_mm[:, 2, corner_indexes[2]],
        ],
        dim=2,
    )
    MCE_error = (
        (pred_bboxes - target_bboxes.float()).norm(2, -1).mean(-1).detach().cpu()
    )
    # Diameter-normalized accuracy requires canonical models and an explicit
    # symmetry policy. It is evaluated separately in common.object_metrics.
    return (add_bias, MCE_error, None)


def rigid_transform_3D(A, B):
    (n, dim) = A.shape
    centroid_A = np.mean(A, axis=0)
    centroid_B = np.mean(B, axis=0)
    H = np.dot(np.transpose(A - centroid_A), B - centroid_B) / n
    (U, s, V) = np.linalg.svd(H)
    R = np.dot(np.transpose(V), np.transpose(U))
    if np.linalg.det(R) < 0:
        s[-1] = -s[-1]
        V[2] = -V[2]
        R = np.dot(np.transpose(V), np.transpose(U))
    varP = np.var(A, axis=0).sum()
    c = 1 / varP * np.sum(s)
    t = -np.dot(c * R, np.transpose(centroid_A)) + np.transpose(centroid_B)
    return (c, R, t)


def rigid_align(A, B):
    (c, R, t) = rigid_transform_3D(A, B)
    A2 = np.transpose(np.dot(c * R, np.transpose(A))) + t
    return A2


def eval_hand_joint(preds_joint, gts_joints_coord_cam):
    sample_num = len(preds_joint)
    MJE_list = []
    PAMJE_list = []
    for n in range(sample_num):
        pred_joint = preds_joint[n].detach().cpu().numpy()
        gt_joints_coord_cam = gts_joints_coord_cam[n].detach().cpu().numpy()
        joints_out_aligned = rigid_align(pred_joint, gt_joints_coord_cam)
        MJE_list.append(
            np.sqrt(np.sum((pred_joint - gt_joints_coord_cam) ** 2, 1)).mean()
        )
        PAMJE_list.append(
            np.sqrt(np.sum((joints_out_aligned - gt_joints_coord_cam) ** 2, 1)).mean()
        )
    return (np.mean(MJE_list), np.mean(PAMJE_list))


def eval_batched_obj_direct(
    out, targets, meta_info, templates, radius=None, obj_names=None
):
    obj_rots = out["obj_rot"].detach().mean(1)
    obj_trans = out["obj_trans"].detach().mean(1)
    device = obj_rots.device
    obj_ids = meta_info["obj_cls"].cpu().tolist()
    vertices = torch.stack(
        [templates[int(index) - 1]["verts"] for index in obj_ids]
    ).to(device)
    predicted = (
        torch.bmm(vertices, batch_rodrigues(obj_rots).reshape(-1, 3, 3).transpose(1, 2))
        + obj_trans[:, None]
    )
    truth = (
        torch.bmm(
            vertices,
            batch_rodrigues(targets["obj_rot"]).reshape(-1, 3, 3).transpose(1, 2),
        )
        + targets["rel_obj_trans"][:, None]
    )
    adds, corners, _ = compute_obj_metrics_dexycb_s(predicted, truth)
    translation = torch.linalg.vector_norm(obj_trans - targets["rel_obj_trans"], dim=-1)
    return (
        adds.mean().item(),
        corners.mean().item(),
        translation.mean().item(),
        None,
        len(vertices),
    )

# ------------------------------------------------------------------------------
# Copyright (c) Microsoft
# Licensed under the MIT License.
# Modified from HFL-Net and DenseMutualAttention
# ------------------------------------------------------------------------------


import os
import random
import cv2
import numpy as np
import torch
from PIL import Image


def transform_coords(pts, affine_trans):
    hom2d = np.concatenate([pts, np.ones([np.array(pts).shape[0], 1])], 1)
    transformed_rows = affine_trans.dot(hom2d.transpose()).transpose()[:, :2]
    return transformed_rows


def transform_img(img, affine_trans, res):
    trans = np.linalg.inv(affine_trans)
    img = img.transform(
        tuple(res),
        Image.AFFINE,
        (trans[0, 0], trans[0, 1], trans[0, 2], trans[1, 0], trans[1, 1], trans[1, 2]),
    )
    return img


def get_affine_transform(center, scale, res, rot=0, K=None):
    rot_mat = np.zeros((3, 3))
    (sn, cs) = (np.sin(rot), np.cos(rot))
    rot_mat[0, :2] = [cs, -sn]
    rot_mat[1, :2] = [sn, cs]
    rot_mat[2, 2] = 1
    origin_rot_center = rot_mat.dot(center.tolist() + [1])[:2]
    post_rot_trans = get_affine_trans_no_rot(origin_rot_center, scale, res)
    total_trans = post_rot_trans.dot(rot_mat)
    if K is not None:
        t_mat = np.eye(3)
        t_mat[0, 2] = -K[0, 2]
        t_mat[1, 2] = -K[1, 2]
        t_inv = t_mat.copy()
        t_inv[:2, 2] *= -1
        transformed_center = t_inv.dot(rot_mat).dot(t_mat).dot(center.tolist() + [1])
        affinetrans_post_rot = get_affine_trans_no_rot(
            transformed_center[:2], scale, res
        )
        return (
            total_trans.astype(np.float32),
            affinetrans_post_rot.astype(np.float32),
            rot_mat.astype(np.float32),
        )
    else:
        return (total_trans.astype(np.float32), rot_mat.astype(np.float32))


def get_affine_trans_no_rot(center, scale, res):
    affinet = np.zeros((3, 3))
    affinet[0, 0] = float(res[0]) / scale
    affinet[1, 1] = float(res[1]) / scale
    affinet[0, 2] = res[1] * (-float(center[0]) / scale + 0.5)
    affinet[1, 2] = res[0] * (-float(center[1]) / scale + 0.5)
    affinet[2, 2] = 1
    return affinet


def rotation_angle(angle, rot_mat, coord_change_mat=None):
    (per_rdg, _) = cv2.Rodrigues(angle)
    if coord_change_mat is not None:
        rot_mat = np.dot(rot_mat, coord_change_mat)
    (resrot, _) = cv2.Rodrigues(np.dot(rot_mat, per_rdg))
    return resrot[:, 0].astype(np.float32)


def get_bbox_joints(joints2d, bbox_factor=1.1):
    (min_x, min_y) = joints2d.min(0)
    (max_x, max_y) = joints2d.max(0)
    c_x = int((max_x + min_x) / 2)
    c_y = int((max_y + min_y) / 2)
    center = np.asarray([c_x, c_y])
    bbox_delta_x = (max_x - min_x) * bbox_factor / 2
    bbox_delta_y = (max_y - min_y) * bbox_factor / 2
    bbox_delta = np.asarray([bbox_delta_x, bbox_delta_y])
    bbox = np.array([*center - bbox_delta, *center + bbox_delta], dtype=np.float32)
    return bbox


def normalize_joints(joints2d, bbox):
    bbox = bbox.reshape(2, 2)
    joints2d = (joints2d - bbox[0, :]) / (bbox[1, :] - bbox[0, :])
    return joints2d


def get_color_params(brightness=0, contrast=0, saturation=0, hue=0):
    if brightness > 0:
        brightness_factor = random.uniform(max(0, 1 - brightness), 1 + brightness)
    else:
        brightness_factor = None
    if contrast > 0:
        contrast_factor = random.uniform(max(0, 1 - contrast), 1 + contrast)
    else:
        contrast_factor = None
    if saturation > 0:
        saturation_factor = random.uniform(max(0, 1 - saturation), 1 + saturation)
    else:
        saturation_factor = None
    if hue > 0:
        hue_factor = random.uniform(-hue, hue)
    else:
        hue_factor = None
    return (brightness_factor, contrast_factor, saturation_factor, hue_factor)


def color_jitter(img, brightness=0, contrast=0, saturation=0, hue=0):
    import torchvision

    (brightness, contrast, saturation, hue) = get_color_params(
        brightness=brightness, contrast=contrast, saturation=saturation, hue=hue
    )
    img_transforms = []
    if brightness is not None:
        img_transforms.append(
            lambda img: torchvision.transforms.functional.adjust_brightness(
                img, brightness
            )
        )
    if saturation is not None:
        img_transforms.append(
            lambda img: torchvision.transforms.functional.adjust_saturation(
                img, saturation
            )
        )
    if hue is not None:
        img_transforms.append(
            lambda img: torchvision.transforms.functional.adjust_hue(img, hue)
        )
    if contrast is not None:
        img_transforms.append(
            lambda img: torchvision.transforms.functional.adjust_contrast(img, contrast)
        )
    random.shuffle(img_transforms)
    jittered_img = img.copy()
    for func in img_transforms:
        jittered_img = func(jittered_img)
    return jittered_img


def get_bbox21_3d_from_dict(vertex):
    bbox21_3d = {}
    for key in vertex:
        vp = vertex[key][:]
        x = vp[:, 0].reshape((1, -1))
        y = vp[:, 1].reshape((1, -1))
        z = vp[:, 2].reshape((1, -1))
        (x_max, x_min, y_max, y_min, z_max, z_min) = (
            np.max(x),
            np.min(x),
            np.max(y),
            np.min(y),
            np.max(z),
            np.min(z),
        )
        p_blb = np.array([x_min, y_min, z_min])
        p_brb = np.array([x_max, y_min, z_min])
        p_blf = np.array([x_min, y_max, z_min])
        p_brf = np.array([x_max, y_max, z_min])
        p_tlb = np.array([x_min, y_min, z_max])
        p_trb = np.array([x_max, y_min, z_max])
        p_tlf = np.array([x_min, y_max, z_max])
        p_trf = np.array([x_max, y_max, z_max])
        p_center = (p_tlb + p_brf) / 2
        p_ble = (p_blb + p_blf) / 2
        p_bre = (p_brb + p_brf) / 2
        p_bfe = (p_blf + p_brf) / 2
        p_bbe = (p_blb + p_brb) / 2
        p_tle = (p_tlb + p_tlf) / 2
        p_tre = (p_trb + p_trf) / 2
        p_tfe = (p_tlf + p_trf) / 2
        p_tbe = (p_tlb + p_trb) / 2
        p_lfe = (p_tlf + p_blf) / 2
        p_lbe = (p_tlb + p_blb) / 2
        p_rfe = (p_trf + p_brf) / 2
        p_rbe = (p_trb + p_brb) / 2
        pts = np.stack(
            (
                p_blb,
                p_brb,
                p_blf,
                p_brf,
                p_tlb,
                p_trb,
                p_tlf,
                p_trf,
                p_ble,
                p_bre,
                p_bfe,
                p_bbe,
                p_tle,
                p_tre,
                p_tfe,
                p_tbe,
                p_lfe,
                p_lbe,
                p_rfe,
                p_rbe,
                p_center,
            )
        )
        bbox21_3d[key] = pts
    return bbox21_3d


def get_diameter(vertex):
    diameters = {}
    for key in vertex:
        vp = vertex[key][:]
        x = vp[:, 0].reshape((1, -1))
        y = vp[:, 1].reshape((1, -1))
        z = vp[:, 2].reshape((1, -1))
        (x_max, x_min, y_max, y_min, z_max, z_min) = (
            np.max(x),
            np.min(x),
            np.max(y),
            np.min(y),
            np.max(z),
            np.min(z),
        )
        diameter_x = abs(x_max - x_min)
        diameter_y = abs(y_max - y_min)
        diameter_z = abs(z_max - z_min)
        diameters[key] = np.sqrt(diameter_x**2 + diameter_y**2 + diameter_z**2)
    return diameters


def get_radius(mesh_list):
    radius = []
    for mesh in mesh_list:
        vp = mesh["verts"].numpy()
        x = vp[:, 0].reshape((1, -1))
        y = vp[:, 1].reshape((1, -1))
        z = vp[:, 2].reshape((1, -1))
        (x_max, x_min, y_max, y_min, z_max, z_min) = (
            np.max(x),
            np.min(x),
            np.max(y),
            np.min(y),
            np.max(z),
            np.min(z),
        )
        diameter_x = abs(x_max - x_min)
        diameter_y = abs(y_max - y_min)
        diameter_z = abs(z_max - z_min)
        radius.append(np.sqrt(diameter_x**2 + diameter_y**2 + diameter_z**2) / 2)
    return radius


def fuse_bbox(bbox_1, bbox_2, img_shape, scale_factor=1.0):
    bbox = np.concatenate((bbox_1.reshape(2, 2), bbox_2.reshape(2, 2)), axis=0)
    (min_x, min_y) = bbox.min(0)
    (min_x, min_y) = (max(0, min_x), max(0, min_y))
    (max_x, max_y) = bbox.max(0)
    (max_x, max_y) = (min(max_x, img_shape[0]), min(max_y, img_shape[1]))
    c_x = int((max_x + min_x) / 2)
    c_y = int((max_y + min_y) / 2)
    center = np.asarray([c_x, c_y])
    delta_x = max_x - min_x
    delta_y = max_y - min_y
    max_delta = max(delta_x, delta_y)
    scale = max_delta * scale_factor
    return (center, scale)


def pixel2cam(joint25d, K):
    x = (joint25d[0] - K[0, 2]) / K[0, 0] * joint25d[2]
    y = (joint25d[1] - K[1, 2]) / K[1, 1] * joint25d[2]
    z = joint25d[2]
    cam_coord = np.array([x, y, z])
    return cam_coord


def get_center_cam(bbox2d, z, K):
    (min_x, min_y) = bbox2d[:2]
    (max_x, max_y) = bbox2d[2:]
    c_x = int((max_x + min_x) / 2)
    c_y = int((max_y + min_y) / 2)
    center = np.asarray([c_x, c_y, z])
    center_cam = pixel2cam(center, K)
    return center_cam


def prepare_model_template(obj_root):
    """Load the 21 simplified YCB OBJ meshes without reordering vertices."""
    from data.dex_ycb_util import _YCB_CLASSES

    (templates, names) = ([], {})
    for index, name in _YCB_CLASSES.items():
        path = os.path.join(obj_root, name, "textured_simple_2000.obj")
        (vertices, faces) = ([], [])
        with open(path) as handle:
            for line in handle:
                fields = line.split()
                if not fields:
                    continue
                if fields[0] == "v":
                    vertices.append([float(value) for value in fields[1:4]])
                elif fields[0] == "f":
                    face = [int(value.split("/")[0]) for value in fields[1:]]
                    face = [
                        value - 1 if value > 0 else len(vertices) + value
                        for value in face
                    ]
                    faces.extend(
                        [
                            [face[0], face[j], face[j + 1]]
                            for j in range(1, len(face) - 1)
                        ]
                    )
        if len(vertices) != 1000:
            raise ValueError(f"Expected 1000 vertices in {path}; got {len(vertices)}")
        templates.append(
            {
                "verts": torch.tensor(vertices, dtype=torch.float32),
                "face": torch.tensor(faces, dtype=torch.long),
            }
        )
        names[index] = name
    return (templates, names)


def apply_mae_mask(image, num_masks=8, patch_size=16):
    """
    对输入图像应用 MAE 风格的遮蔽掩码。

    Args:
        image (torch.Tensor): 输入图像，形状 (3, H, W)，H 和 W 需能被 patch_size 整除。
        num_masks (int): 需要遮蔽的块数量。
        patch_size (int): 每个遮蔽块的大小。

    Returns:
        masked_image (torch.Tensor): 遮蔽后的图像。
        mask (torch.Tensor): 掩码矩阵，1 表示遮蔽，0 表示未遮蔽。
    """
    (_, H, W) = image.shape
    assert H % patch_size == 0 and W % patch_size == 0, "H, W 必须能被 patch_size 整除"
    num_patches_y = H // patch_size
    num_patches_x = W // patch_size
    total_patches = num_patches_x * num_patches_y
    mask_indices = torch.randperm(total_patches)[:num_masks]
    mask = torch.zeros((num_patches_y, num_patches_x))
    mask.view(-1)[mask_indices] = 1
    masked_image = image.clone()
    for i in range(num_patches_y):
        for j in range(num_patches_x):
            if mask[i, j] == 1:
                (y_start, y_end) = (i * patch_size, (i + 1) * patch_size)
                (x_start, x_end) = (j * patch_size, (j + 1) * patch_size)
                noise = torch.randn(3, patch_size, patch_size)
                masked_image[:, y_start:y_end, x_start:x_end] = noise
    return (masked_image, mask)


def mask_tokens(inputs, tokenizer, mlm_probability=0.5):
    """Mask text tokens on the input device for the auxiliary MLM objective."""
    inputs = inputs.clone()
    labels = inputs.clone()
    special = [
        tokenizer.get_special_tokens_mask(row, already_has_special_tokens=True)
        for row in labels.tolist()
    ]
    probabilities = torch.full(labels.shape, mlm_probability, device=inputs.device)
    probabilities.masked_fill_(
        torch.tensor(special, dtype=torch.bool, device=inputs.device), 0
    )
    masked = torch.bernoulli(probabilities).bool()
    labels[~masked] = -100
    replace = torch.rand(labels.shape, device=inputs.device).lt(0.8) & masked
    inputs[replace] = tokenizer.mask_token_id
    randomize = (
        torch.rand(labels.shape, device=inputs.device).lt(0.5) & masked & ~replace
    )
    random_words = torch.randint(len(tokenizer), labels.shape, device=inputs.device)
    inputs[randomize] = random_words[randomize]
    return (inputs, labels)

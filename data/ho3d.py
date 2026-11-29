"""HO3Dv2 data preprocessing for the shared GenHOI model."""

# Geometry follows the existing HOISDF/HFL-Net HO3D preprocessing.
import json
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from data import dataset_util as geometry
from main.config import cfg

CV = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
JOINTS_MANO_TO_SIMPLE = [
    0,
    13,
    14,
    15,
    16,
    1,
    2,
    3,
    17,
    4,
    5,
    6,
    18,
    10,
    11,
    12,
    19,
    7,
    8,
    9,
    20,
]
HO3D_OBJECTS = [
    "011_banana",
    "021_bleach_cleanser",
    "003_cracker_box",
    "035_power_drill",
    "025_mug",
    "006_mustard_bottle",
    "019_pitcher_base",
    "010_potted_meat_can",
    "037_scissors",
    "004_sugar_box",
]


def project(points, camera):
    projected = points @ camera.T
    return projected[:, :2] / projected[:, 2:]


def object_pose(annotation):
    rotation = CV @ cv2.Rodrigues(np.asarray(annotation["objRot"]).reshape(3))[0]
    translation = CV @ np.asarray(annotation["objTrans"]).reshape(3)
    return cv2.Rodrigues(rotation)[0].reshape(3).astype(np.float32), translation.astype(
        np.float32
    )


class HO3DDataset(Dataset):
    def __init__(self, mode="train", objects_dir=None):
        if mode not in ("train", "evaluation"):
            raise ValueError(mode)
        self.mode = mode
        objects_dir = objects_dir or cfg.object_models_dir
        self.root = Path(cfg.ho3d_data_dir)
        self.sdf_root = Path(cfg.ho3d_sdf_dir)
        self._metadata = OrderedDict()
        self._sdf = OrderedDict()
        self._near = OrderedDict()
        self._texts = {}
        self.size = cfg.input_img_shape[0]
        self.hmap = cfg.output_hm_shape[0]
        if mode == "train":
            annotations = json.loads(
                (Path(cfg.annotation_dir) / "ho3d_train_data.json").read_text()
            )
            self.sdf_index = np.load(
                self.sdf_root / "sdf_index.npy", allow_pickle=True
            ).item()
            present = {
                path.stem
                for path in (self.sdf_root / "train/sdf_processed").glob("*.npy")
            }
            self.annotations = [
                sample
                for sample in annotations
                if sample["seqName_id"].replace("/", "_") in present
                and min(self.sdf_index[sample["seqName_id"].replace("/", "_")]) > 0
            ]
            self.names = [sample["seqName_id"] for sample in self.annotations]
            self.excluded_samples = len(annotations) - len(self.names)
        else:
            self.names = (self.root / "evaluation.txt").read_text().splitlines()
            models = {
                name: np.loadtxt(Path(objects_dir) / name / "points.xyz")
                for name in HO3D_OBJECTS
            }
            self.boxes = geometry.get_bbox21_3d_from_dict(models)
            self.excluded_samples = 0

    @staticmethod
    def _cached(cache, key, loader, limit=512):
        if key not in cache:
            cache[key] = loader()
            if len(cache) > limit:
                cache.popitem(last=False)
        else:
            cache.move_to_end(key)
        return cache[key]

    def __len__(self):
        return len(self.names)

    def _sample_sdf(self, key):
        path = self.sdf_root / "train/sdf_processed" / f"{key}.npy"
        array = self._cached(self._sdf, key, lambda: np.load(path, mmap_mode="r"), 64)
        hand_count, obj_count = map(int, self.sdf_index[key])
        if len(array) != hand_count + obj_count:
            raise ValueError(f"SDF count mismatch: {path}")

        def pick(candidates, count):
            return np.random.choice(candidates, count, replace=len(candidates) < count)

        def get_near():
            hand = np.flatnonzero(
                np.abs(array[:hand_count, 3]) < cfg.points_filter_dist
            )
            obj = (
                np.flatnonzero(np.abs(array[hand_count:, 4]) < cfg.points_filter_dist)
                + hand_count
            )
            return hand if len(hand) else np.arange(hand_count), (
                obj if len(obj) else np.arange(hand_count, len(array))
            )

        near_hand, near_obj = self._cached(self._near, key, get_near)
        indices = np.concatenate(
            [
                pick(np.arange(hand_count), cfg.num_samp_hand),
                pick(np.arange(hand_count, len(array)), cfg.num_samp_obj),
                pick(near_hand, cfg.num_samp_hand),
                pick(near_obj, cfg.num_samp_obj),
            ]
        )
        return np.array(array[indices, :5], dtype=np.float32, copy=True)

    def __getitem__(self, index):
        name = self.names[index]
        sequence, frame = name.split("/")
        folder = self.root / self.mode / sequence
        image_path = folder / "rgb" / f"{frame}.png"
        image = Image.open(image_path).convert("RGB")
        annotation = self._cached(
            self._metadata,
            name,
            lambda: np.load(folder / "meta" / f"{frame}.pkl", allow_pickle=True),
        )
        if name not in self._texts:
            text_path = image_path.with_suffix(".txt")
            if self.mode == "train" and not text_path.exists():
                raise FileNotFoundError(
                    f"Training text description missing: {text_path}"
                )
            self._texts[name] = text_path.read_text() if text_path.exists() else ""
        text = self._texts[name]
        rotation, translation = object_pose(annotation)
        object_name = annotation["objName"]
        camera = np.asarray(annotation["camMat"], dtype=np.float32).copy()
        if self.mode == "train":
            record = self.annotations[index]
            joints = np.array(record["joints_3d"], dtype=np.float32)
            joint_uv = project(joints, camera)
            obj_uv = np.asarray(record["obj_p2ds"], dtype=np.float32).copy()
            mano = np.asarray(record["mano_params"], dtype=np.float32).copy()
            sdf = self._sample_sdf(name.replace("/", "_"))
            segmentation = cv2.imread(str(folder / "seg" / f"{frame}.jpg"))
            if segmentation is None:
                raise FileNotFoundError(folder / "seg" / f"{frame}.jpg")
            segmentation = cv2.cvtColor(
                cv2.resize(segmentation, (640, 480), interpolation=cv2.INTER_NEAREST),
                cv2.COLOR_BGR2RGB,
            )
            hand_mask = Image.fromarray((segmentation[:, :, 0] > 200).astype(np.uint8))
            obj_mask = Image.fromarray((segmentation[:, :, 2] > 200).astype(np.uint8))
            hand_crop = geometry.get_bbox_joints(joint_uv, bbox_factor=1.5)
            obj_crop = geometry.get_bbox_joints(obj_uv, bbox_factor=1.5)
            center, scale = geometry.fuse_bbox(hand_crop, obj_crop, image.size)
            center = center + 0.1 * scale * np.random.uniform(-1, 1, size=2)
            scale *= np.clip(1 + 0.2 * np.random.randn(), 0.8, 1.2)
            angle = np.random.uniform(-np.pi, np.pi)
            affine, post_rotation, rot = geometry.get_affine_transform(
                center, scale, [self.size, self.size], rot=angle, K=camera
            )
            mano[:3] = geometry.rotation_angle(mano[:3], rot, coord_change_mat=CV)
            joints = joints @ rot.T
            sdf[:, :3] = sdf[:, :3] @ rot.T
            rotation = (
                cv2.Rodrigues(rot @ cv2.Rodrigues(rotation)[0])[0]
                .reshape(3)
                .astype(np.float32)
            )
            translation = rot @ translation
            camera = post_rotation @ camera
            joint_uv = geometry.transform_coords(joint_uv, affine)
            obj_uv = geometry.transform_coords(obj_uv, affine)
            hand_box = geometry.get_bbox_joints(joint_uv, bbox_factor=1.2)
            obj_box = geometry.get_bbox_joints(obj_uv, bbox_factor=1.0)
            hand_mask = np.array(
                geometry.transform_img(
                    hand_mask, affine, [self.size, self.size]
                ).resize((self.hmap, self.hmap), Image.Resampling.NEAREST),
                dtype=np.float32,
            )
            obj_mask = np.array(
                geometry.transform_img(obj_mask, affine, [self.size, self.size]).resize(
                    (self.hmap, self.hmap), Image.Resampling.NEAREST
                ),
                dtype=np.float32,
            )
            root = joints[0].copy()
            relative_joints = joints - root
            joint_target = joint_uv / self.size * self.hmap
        else:
            raw_box = np.asarray(annotation["handBoundingBox"], dtype=np.float32)
            root = CV @ np.asarray(annotation["handJoints3D"], dtype=np.float32)
            bbox_points = (
                self.boxes[object_name] @ cv2.Rodrigues(rotation)[0].T + translation
            )
            obj_uv = project(bbox_points, camera)
            hand_crop = geometry.get_bbox_joints(raw_box.reshape(2, 2), bbox_factor=1.5)
            obj_crop = geometry.get_bbox_joints(obj_uv, bbox_factor=1.5)
            center, scale = geometry.fuse_bbox(hand_crop, obj_crop, image.size)
            affine, _ = geometry.get_affine_transform(
                center, scale, [self.size, self.size]
            )
            hand_box = geometry.transform_coords(
                geometry.get_bbox_joints(
                    raw_box.reshape(2, 2), bbox_factor=1.2
                ).reshape(2, 2),
                affine,
            ).reshape(4)
            obj_box = geometry.transform_coords(
                geometry.get_bbox_joints(obj_uv, bbox_factor=1.0).reshape(2, 2), affine
            ).reshape(4)
            camera = affine @ camera
            # HO3D evaluation does not expose full hand GT or training SDF.
            # These placeholders satisfy auxiliary-loss inputs only; predictions never use them.
            mano = np.zeros(58, dtype=np.float32)
            relative_joints = np.zeros((21, 3), dtype=np.float32)
            joint_target = np.zeros((21, 2), dtype=np.float32)
            hand_mask = obj_mask = np.zeros((self.hmap, self.hmap), dtype=np.float32)
            sdf = None
        image = geometry.transform_img(image, affine, [self.size, self.size])
        image = (
            torch.from_numpy(
                np.array(image, dtype=np.float32).transpose(2, 0, 1).copy()
            )
            / 255.0
        )
        if self.mode == "evaluation":
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(42 + index)
                masked_image, mask = geometry.apply_mae_mask(
                    image, num_masks=8, patch_size=16
                )
        else:
            masked_image, mask = geometry.apply_mae_mask(
                image, num_masks=8, patch_size=16
            )
        center = geometry.get_center_cam(obj_box, 0.5244322, camera).astype(np.float32)
        if sdf is not None:
            h, o = cfg.num_samp_hand, cfg.num_samp_obj
            hand_sdf = sdf[:h].copy()
            obj_sdf = sdf[h : h + o].copy()
            hand_sdf[:, :3] -= root
            obj_sdf[:, :3] -= center
            hand_sdf *= cfg.hand_sdf_scale
            obj_sdf *= cfg.obj_sdf_scale
            hand_pre = (sdf[h + o : 2 * h + o, :3] - root) * cfg.hand_sdf_scale
            obj_pre = (sdf[2 * h + o :, :3] - center) * cfg.obj_sdf_scale
        else:
            hand_sdf = np.zeros((cfg.num_samp_hand, 5), dtype=np.float32)
            obj_sdf = np.zeros((cfg.num_samp_obj, 5), dtype=np.float32)
            hand_pre = np.zeros((cfg.num_samp_hand, 3), dtype=np.float32)
            obj_pre = np.zeros((cfg.num_samp_obj, 3), dtype=np.float32)
        inputs = {
            "img": image,
            "img_masked": masked_image,
            "mask": mask,
            "text": text,
            "hand_sdf_points": hand_sdf[:, :3],
            "obj_sdf_points": obj_sdf[:, :3],
            "hand_pre_points": hand_pre.astype(np.float32),
            "obj_pre_points": obj_pre.astype(np.float32),
        }
        targets = {
            "joint_coord": joint_target.astype(np.float32),
            "joint_cam_no_trans": relative_joints.astype(np.float32) * 1000,
            "obj_rot": rotation.astype(np.float32),
            "rel_obj_trans": (translation - center).astype(np.float32),
            "obj_seg": obj_mask,
            "hand_seg": hand_mask,
            "hand_sdf": hand_sdf[:, 3],
            "obj_sdf": obj_sdf[:, 4],
            "mano_param": mano,
        }
        metadata = {
            "cam_intr": camera.astype(np.float32),
            "mano_root": root.astype(np.float32),
            "obj_center_cam": center,
            "bbox_hand": hand_box.astype(np.float32),
            "bbox_obj": obj_box.astype(np.float32),
            "obj_name": object_name,
            "sample_name": name,
        }
        return inputs, targets, metadata

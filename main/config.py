"""Shared GenHOI architecture and portable DexYCB/HO3D asset paths."""

import json
import os
import random
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def fix_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Config:
    DEFAULTS = {
        "ClampingDistance": 0.15,
        "ClassifierBranch": False,
        "PointFeatSize": 33,
        "bins_n": 64,
        "cls_weight": 1.0,
        "data_split": "s3",
        "dataset": "dexycb",
        "dec_layers": 4,
        "dim_feedforward": 1024,
        "dropout": 0.1,
        "enc_layers": 6,
        "end_epoch": 80,
        "eval_batch_size": 16,
        "eval_mesh": True,
        "hand_cls_dist": 0.04,
        "hand_sdf_scale": 3.1,
        "hidden_dim": 256,
        "hm_weight": 0.001,
        "input_img_shape": (256, 256),
        "joint_weight": 0.1,
        "lambda_joints3d": 10000.0,
        "lambda_manopose": 10,
        "lambda_manoshape": 0.1,
        "lambda_verts3d": 10000.0,
        "lr": 0.0001,
        "lr_decay_gamma": 0.7,
        "lr_drop": 9,
        "mano_lambda_regulshape": 1e-06,
        "mano_num_queries": 17,
        "mano_shape_indx": 16,
        "mutliscale_dim": 992,
        "mutliscale_layers": ["stride2", "stride4", "stride8", "stride16", "stride32"],
        "nheads": 4,
        "num_class": 6,
        "num_samp_hand": 600,
        "num_samp_obj": 200,
        "num_thread": 4,
        "obj_cls_dist": 0.05,
        "obj_depth_mean_value": None,
        "obj_hm_weight": 1,
        "obj_rot_weight": 0.7,
        "obj_sdf_scale": 3.1,
        "obj_trans_weight": 100.0,
        "output_hm_shape": (128, 128, 128),
        "point_sampling_epoch": 40,
        "points_filter_dist": 0.05,
        "pre_norm": False,
        "prefetch_factor": 1,
        "random_move_dist": [0.03, 0.05, 0.07],
        "random_ratio": [0.3, 0.7],
        "sdf_cls_weight": 10,
        "sdf_hand_weight": 50,
        "sdf_obj_weight": 25,
        "sigma": 1.25,
        "test_batch_size": 16,
        "test_seg_thresh": 0.1,
        "train_batch_size": 16,
        "use_big_decoder": False,
        "use_inverse_kinematics": False,
    }
    PATHS = {
        "dexycb_data_dir": "datasets/DexYCB",
        "fast_data_dir": "datasets/DexYCB",
        "image_fast_path": "datasets/DexYCB",
        "annotation_dir": "datasets/annotations",
        "simple_object_models_dir": "datasets/simple_ycb_models",
        "bert_model_dir": "bert-base-uncased",
        "mano_model_dir": "tool/mano_models",
        "output_dir": "outputs/dexycb",
        "ho3d_data_dir": "datasets/HO3D_v2",
        "ho3d_sdf_dir": "datasets/HO3D_SDF",
        "object_models_dir": "datasets/ycb_models",
        "ho3d_grasp_labels": "datasets/HO3D_v2/grasp_test.npy",
        "dinov2_repo_dir": "external/dinov2",
        "dinov2_weights_path": "ckpts/dinov2_vitb14_pretrain.pth",
    }

    def __init__(self):
        self.root_dir = str(ROOT)
        for key, value in self.DEFAULTS.items():
            setattr(self, key, value)
        self.setting = "dexycb"
        self.gpu_ids = "0"
        self.num_gpus = 1
        self.continue_train = False
        self.load()

    def load(self, path=None, dataset="dexycb"):
        if dataset not in ("dexycb", "ho3d"):
            raise ValueError("dataset must be dexycb or ho3d")
        path = path or os.environ.get("GENHOI_CONFIG")
        local = ROOT / (
            "config.ho3d.local.json" if dataset == "ho3d" else "config.local.json"
        )
        if path is None and local.exists():
            path = local
        values = json.loads(Path(path).read_text()) if path else {}
        unknown = set(values) - set(self.PATHS)
        if unknown:
            raise ValueError(f"Unknown path settings: {sorted(unknown)}")
        for key, default in self.PATHS.items():
            if key == "output_dir" and dataset == "ho3d":
                default = "outputs/ho3d"
            value = Path(os.path.expandvars(values.get(key, default))).expanduser()
            setattr(self, key, str(value if value.is_absolute() else ROOT / value))
        self.dataset = self.setting = dataset
        self.split_protocol = (
            "dexycb_s3_trainval_right_hand_sdf_subset"
            if dataset == "dexycb"
            else "ho3d_v2_official_train_evaluation"
        )
        self.obj_depth_mean_value = 0.5244322 if dataset == "ho3d" else None
        self.setup_out_dirs("train")

    def calc_mutliscale_dim(self, use_big_decoder=False):
        if use_big_decoder:
            raise ValueError("The released DexYCB checkpoint uses the small decoder.")
        self.mutliscale_dim = 992

    def setup_out_dirs(self, name):
        self.model_dir_name = name
        self.log_dir = str(Path(self.output_dir) / "log" / name)
        self.model_dir = str(Path(self.output_dir) / "model_dump" / name)
        self.tensorboard_dir = str(Path(self.output_dir) / "tensorboard" / name)
        self.base_log_dir = str(Path(self.output_dir) / "log")

    def set_args(self, gpu_ids, model_dir_name, continue_train=False):
        self.gpu_ids = gpu_ids
        self.num_gpus = len(gpu_ids.split(","))
        self.continue_train = continue_train
        self.setup_out_dirs(model_dir_name)

    def create_run_dirs(self):
        for path in (self.log_dir, self.model_dir, self.tensorboard_dir):
            Path(path).mkdir(parents=True, exist_ok=True)

    def create_log_dir(self):
        Path(self.log_dir).mkdir(parents=True, exist_ok=True)


cfg = Config()

"""HO3D configuration, encoder-interface, and preprocessing regression tests."""

import json
from pathlib import Path
import pickle
import random
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn

from common.runtime import evaluation_randomness
from data.ho3d import HO3DDataset, HO3D_OBJECTS
from main.config import Config, ROOT, cfg
from main.model_ho3d import DinoBackbone, get_model


class HO3DConfigTests(unittest.TestCase):
    def test_dataset_profile_paths_and_depth_reset_between_datasets(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "paths.json"
            path.write_text(json.dumps({"ho3d_data_dir": "datasets/custom_ho3d"}))
            config = Config()
            config.load(path, dataset="ho3d")
            self.assertEqual(config.dataset, "ho3d")
            self.assertEqual(Path(config.ho3d_data_dir), ROOT / "datasets/custom_ho3d")
            self.assertAlmostEqual(config.obj_depth_mean_value, 0.5244322)
            self.assertEqual(Path(config.output_dir), ROOT / "outputs/ho3d")
            self.assertEqual(config.mutliscale_dim, 992)
            config.load(path, dataset="dexycb")
            self.assertEqual(config.dataset, "dexycb")
            self.assertIsNone(config.obj_depth_mean_value)
            self.assertEqual(Path(config.output_dir), ROOT / "outputs/dexycb")

    def test_evaluation_rng_restores_training_streams(self):
        random.seed(17)
        np.random.seed(17)
        torch.manual_seed(17)
        states = random.getstate(), np.random.get_state(), torch.get_rng_state()
        with evaluation_randomness("cpu", seed=42):
            random.random()
            np.random.rand()
            torch.rand(3)
        self.assertEqual(random.getstate(), states[0])
        np.testing.assert_array_equal(np.random.get_state()[1], states[1][1])
        self.assertEqual(np.random.get_state()[2:], states[1][2:])
        torch.testing.assert_close(torch.get_rng_state(), states[2], atol=0, rtol=0)


class HO3DDataTests(unittest.TestCase):
    def test_evaluation_camera_conversion_masks_and_no_training_sdf_dependency(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "evaluation/SEQ/rgb").mkdir(parents=True)
            (root / "evaluation/SEQ/meta").mkdir()
            (root / "evaluation.txt").write_text("SEQ/0000\n")
            Image.fromarray(np.full((480, 640, 3), 170, dtype=np.uint8)).save(
                root / "evaluation/SEQ/rgb/0000.png"
            )
            annotation = {
                "objRot": np.zeros(3),
                "objTrans": np.array([0, 0, -0.5]),
                "objName": "019_pitcher_base",
                "camMat": np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1]]),
                "handBoundingBox": np.array([200, 150, 400, 350]),
                "handJoints3D": np.array([0, 0, -0.5]),
            }
            with (root / "evaluation/SEQ/meta/0000.pkl").open("wb") as handle:
                pickle.dump(annotation, handle)
            vertices = np.array(
                [
                    [-0.02, -0.02, -0.02],
                    [0.02, 0.02, 0.02],
                    [0, 0.02, -0.02],
                    [0.02, -0.02, 0],
                ]
            )
            for name in HO3D_OBJECTS:
                model_dir = root / "models" / name
                model_dir.mkdir(parents=True)
                np.savetxt(model_dir / "points.xyz", vertices)
            with patch.multiple(
                cfg,
                ho3d_data_dir=str(root),
                ho3d_sdf_dir=str(root / "no_sdf"),
                object_models_dir=str(root / "models"),
            ):
                dataset = HO3DDataset("evaluation")
                state = torch.get_rng_state()
                a = dataset[0]
                torch.testing.assert_close(torch.get_rng_state(), state, atol=0, rtol=0)
                b = dataset[0]
            self.assertEqual(a[2]["sample_name"], "SEQ/0000")
            self.assertEqual(a[2]["obj_name"], "019_pitcher_base")
            self.assertEqual(tuple(a[0]["img"].shape), (3, 256, 256))
            torch.testing.assert_close(
                a[0]["img_masked"], b[0]["img_masked"], atol=0, rtol=0
            )
            np.testing.assert_allclose(
                a[1]["rel_obj_trans"] + a[2]["obj_center_cam"], [0, 0, 0.5], atol=1e-7
            )
            np.testing.assert_allclose(
                cv2.Rodrigues(a[1]["obj_rot"])[0], np.diag([1, -1, -1]), atol=1e-6
            )
            np.testing.assert_allclose(a[2]["mano_root"], [0, 0, 0.5], atol=1e-7)
            self.assertEqual(a[0]["hand_sdf_points"].shape, (600, 3))
            self.assertEqual(a[0]["obj_sdf_points"].shape, (200, 3))


class StubDino(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))

    def forward_features(self, image):
        self.last_shape = tuple(image.shape)
        return {
            "x_prenorm": self.weight
            * torch.ones(image.shape[0], 257, 768, device=image.device)
        }


class HO3DEncoderTests(unittest.TestCase):
    def test_encoder_preserves_resnet_interface_and_frozen_mode(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "hubconf.py").touch()
            with patch.object(cfg, "dinov2_repo_dir", folder), patch(
                "torch.hub.load", return_value=StubDino()
            ), patch(
                "torch.load",
                side_effect=AssertionError(
                    "Inference must not require pretraining weights"
                ),
            ):
                backbone = DinoBackbone(pretrained=False).train()
            self.assertFalse(backbone.dinov2.training)
            self.assertTrue(backbone.projections.training)
            self.assertFalse(any(p.requires_grad for p in backbone.dinov2.parameters()))
            with torch.no_grad():
                final, features = backbone(torch.zeros(1, 3, 256, 256))
            self.assertEqual(backbone.dinov2.last_shape, (1, 3, 224, 224))
            for name, channels in backbone.channels.items():
                stride = int(name.removeprefix("stride"))
                self.assertEqual(
                    tuple(features[name].shape),
                    (1, channels, 256 // stride, 256 // stride),
                )
            self.assertEqual(tuple(final.shape), (1, 2048, 8, 8))

    def test_factory_replaces_only_encoder_and_preserves_task_rng(self):
        class Control(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone_net = nn.Linear(3, 3)
                self.head = nn.Linear(3, 2)

            def freeze_stages(self):
                pass

        class Replacement(nn.Module):
            def __init__(self, pretrained):
                super().__init__()
                self.dinov2 = nn.Linear(4, 4).requires_grad_(False)

        torch.manual_seed(42)
        control = Control()
        expected_rng = torch.get_rng_state()
        torch.manual_seed(42)
        with patch(
            "main.model_ho3d.get_control_model", side_effect=lambda mode: Control()
        ), patch("main.model_ho3d.DinoBackbone", Replacement):
            model = get_model("test", backbone="dinov2")
        torch.testing.assert_close(
            model.head.weight, control.head.weight, atol=0, rtol=0
        )
        torch.testing.assert_close(model.head.bias, control.head.bias, atol=0, rtol=0)
        torch.testing.assert_close(torch.get_rng_state(), expected_rng, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()

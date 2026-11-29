"""Regression tests for the UniHOPE-compatible object evaluation protocol."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from common.object_metrics import (
    attach_grasp_labels,
    canonical_diameter,
    evaluate_pose_file,
    load_poses,
    pose_errors,
    save_poses,
    summarize_errors,
    validate_poses,
)
from common.runtime import collect_object_poses, concatenate_poses


class ObjectMetricTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(18)
        self.vertices = rng.uniform(-0.1, 0.1, (37, 3))
        self.identity = np.eye(3)

    def test_add_and_adds_match_unihope_pairwise_formulas(self):
        pred_rot, gt_rot = Rotation.from_rotvec(
            [[0.2, 0.6, -0.3], [-0.3, 0.7, 0.1]]
        ).as_matrix()
        pred_t, gt_t = np.array([0.01, -0.02, 0.6]), np.array([0.02, 0.03, 0.5])
        pred = self.vertices @ pred_rot.T + pred_t
        gt = self.vertices @ gt_rot.T + gt_t
        pairwise = np.linalg.norm(pred[:, None] - gt[None], axis=-1)
        add, adds = pose_errors(self.vertices, pred_rot, pred_t, gt_rot, gt_t)
        self.assertAlmostEqual(
            add, np.linalg.norm(pred - gt, axis=-1).mean(), places=12
        )
        self.assertAlmostEqual(adds, pairwise.min(axis=1).mean(), places=12)

    def test_corresponding_add_and_nearest_adds_are_distinct(self):
        vertices = np.array([[-1, 0, 0], [1, 0, 0]], dtype=float)
        rotation = np.diag([-1, -1, 1])
        add, adds = pose_errors(
            vertices, rotation, np.zeros(3), self.identity, np.zeros(3)
        )
        self.assertEqual(add, 2)
        self.assertEqual(adds, 0)

    def test_diameter_uses_canonical_aabb_without_world_rotation(self):
        vertices = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0]], dtype=float)
        self.assertAlmostEqual(canonical_diameter(vertices), np.sqrt(5))
        rotation = Rotation.from_rotvec([0, 0, 0.5]).as_matrix()
        self.assertNotAlmostEqual(canonical_diameter(vertices @ rotation.T), np.sqrt(5))

    def test_boundary_is_inclusive_and_uses_explicit_symmetry_policy(self):
        names = np.array(["009_gelatin_box", "036_wood_block", "019_pitcher_base"])
        errors = np.array([0.5, 0.8, 0.8])
        adds = np.array([0.1, 0.1, 0.1])
        dex = summarize_errors(names, errors, adds, np.ones(3), "dexycb")
        ho = summarize_errors(names, errors, adds, np.ones(3), "ho3d")
        self.assertEqual(dex["all"]["all"]["weighted"]["metrics"]["ADD-0.5D_hits"], 2)
        self.assertEqual(ho["all"]["all"]["weighted"]["metrics"]["ADD-0.5D_hits"], 1)
        self.assertEqual(
            dex["all"]["all"]["weighted"]["metrics"]["ADD_raw-0.5D_hits"], 1
        )
        self.assertEqual(dex["all"]["all"]["weighted"]["metrics"]["ADDS-0.5D_hits"], 3)
        self.assertEqual(ho["all"]["all"]["weighted"]["metrics"]["ADDS-0.5D_hits"], 3)
        self.assertEqual(ho["all"]["unseen"]["weighted"]["samples"], 1)

    def test_grasp_filter_denominators_weighted_and_macro(self):
        names = np.array(["a", "a", "a", "b"])
        errors = np.array([0.1, 0.1, 0.1, 0.8])
        result = summarize_errors(
            names, errors, errors, np.ones(4), "dexycb", [1, 1, 0, 1], [1, 0, 1, 1]
        )
        self.assertEqual(
            result["all"]["all"]["weighted"]["metrics"]["ADD-0.5D_percent"], 75
        )
        self.assertEqual(result["all"]["all"]["macro_percent"]["ADD-0.5D_percent"], 50)
        self.assertEqual(result["gt"]["all"]["weighted"]["samples"], 3)
        self.assertEqual(result["gt"]["all"]["weighted"]["metrics"]["ADD-0.5D_hits"], 2)
        self.assertEqual(result["pred-gt"]["all"]["weighted"]["samples"], 2)

    def test_threshold_multiplication_matches_reference_at_float_boundary(self):
        # Dividing the error by D can round above 0.1 at the inclusive boundary.
        error = 0.1 * 3.0
        result = summarize_errors(np.array(["a"]), [error], [error], [3.0], "ho3d")
        self.assertEqual(
            result["all"]["all"]["weighted"]["metrics"]["ADD-0.1D_hits"], 1
        )

    def test_auc_is_distinct_from_threshold_success(self):
        errors = np.array([0, 0.25, 0.5, 1])
        m = summarize_errors(np.array(["a"] * 4), errors, errors, np.ones(4), "ho3d")[
            "all"
        ]["all"]["weighted"]["metrics"]
        self.assertEqual(m["ADD-0.5D_percent"], 75)
        self.assertEqual(m["ADD_AUC_0_to_0.5D_percent"], 37.5)

    def test_raw_distance_reports_do_not_override_symmetry_selected_score(self):
        result = summarize_errors(
            np.array(["036_wood_block"]), [0.8], [0.2], [1.0], "dexycb"
        )
        metrics = result["all"]["all"]["weighted"]["metrics"]
        self.assertEqual(metrics["ADD-0.5D_percent"], 100)
        self.assertEqual(metrics["ADD_raw-0.5D_percent"], 0)
        self.assertEqual(metrics["ADDS-0.5D_percent"], 100)
        self.assertEqual(metrics["ADD_raw_AUC_0_to_0.5D_percent"], 0)
        self.assertAlmostEqual(metrics["ADDS_AUC_0_to_0.5D_percent"], 60)

    def test_invalid_predictions_fail_without_changing_denominator(self):
        add, adds = pose_errors(
            self.vertices, self.identity, [np.nan, 0, 0], self.identity, [0, 0, 0]
        )
        m = summarize_errors(np.array(["a", "a"]), [0, add], [0, adds], [1, 1], "ho3d")[
            "all"
        ]["all"]["weighted"]
        self.assertEqual(m["samples"], 2)
        self.assertEqual(m["invalid_predictions"], 1)
        self.assertEqual(m["metrics"]["ADD-0.5D_percent"], 50)
        self.assertIsNone(m["metrics"]["ADD_mean_cm"])
        json.dumps(m, allow_nan=False)
        with self.assertRaises(ValueError):
            pose_errors(
                self.vertices, self.identity, [0, 0, 0], np.zeros((3, 3)), [0, 0, 0]
            )

    def test_empty_grasp_group_is_null_instead_of_zero_accuracy(self):
        result = summarize_errors(np.array(["a"]), [0], [0], [1], "ho3d", [0])
        self.assertEqual(result["gt"]["all"]["weighted"]["samples"], 0)
        self.assertIsNone(result["gt"]["all"]["weighted"]["metrics"])
        self.assertIsNone(result["all"]["unseen"]["weighted"]["metrics"])

    def poses(self):
        return {
            "sample_names": np.array(["frame/0001", "frame/0002"]),
            "object_names": np.array(["009_gelatin_box"] * 2),
            "pred_rot": np.stack([self.identity] * 2),
            "gt_rot": np.stack([self.identity] * 2),
            "pred_trans": np.array([[0, 0, 0], [1, 0, 0.0]]),
            "gt_trans": np.zeros((2, 3)),
        }

    def test_saved_pose_evaluation_uses_all_vertices_and_persists_provenance(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = root / "models/009_gelatin_box"
            model.mkdir(parents=True)
            np.savetxt(model / "points.xyz", self.vertices)
            path = root / "poses.npz"
            save_poses(path, self.poses(), {"seed": 42})
            labels = root / "labels.npy"
            np.save(labels, {"frame/0001": 1, "frame/0002": 0})
            report = evaluate_pose_file(
                path,
                root / "models",
                "dexycb",
                root / "scores",
                labels,
                require_grasp_labels=True,
            )
            self.assertEqual(report["prediction_metadata"]["seed"], 42)
            self.assertEqual(report["models"]["009_gelatin_box"]["vertices"], 37)
            self.assertEqual(
                report["scores"]["all"]["all"]["weighted"]["metrics"][
                    "ADD-0.5D_percent"
                ],
                50,
            )
            self.assertEqual(
                report["scores"]["gt"]["all"]["weighted"]["metrics"][
                    "ADD-0.5D_percent"
                ],
                100,
            )
            self.assertTrue((root / "scores/object_results.json").exists())
            self.assertTrue((root / "scores/object_errors.npz").exists())
            recomputed = evaluate_pose_file(
                root / "scores/object_errors.npz",
                root / "models",
                "dexycb",
                root / "recomputed",
                require_grasp_labels=True,
            )
            self.assertEqual(recomputed["scores"], report["scores"])
            restored, _ = load_poses(path)
            with self.assertRaises(ValueError):
                evaluate_pose_file(
                    path, root / "models", "dexycb", require_grasp_labels=True
                )
            np.save(labels, {"frame/0001": 1})
            with self.assertRaises(ValueError):
                attach_grasp_labels(restored, labels)

    def test_distributed_pose_merge_has_no_padding_and_rejects_duplicates(self):
        poses = self.poses()
        shards = [
            {key: value[rank::2] for key, value in poses.items()} for rank in range(2)
        ]
        merged = concatenate_poses(shards)
        self.assertEqual(validate_poses(merged), 2)
        with self.assertRaises(ValueError):
            validate_poses(concatenate_poses([merged, merged]))

    def test_left_hand_reflection_and_camera_translation_are_undone(self):
        original_rotvec = torch.tensor([[0.2, 0.4, -0.3]])
        mirrored_rotvec = original_rotvec * torch.tensor([[1, -1, -1]])
        relative_t = torch.tensor([[0.1, 0.2, 0.3]])
        center = torch.tensor([[0.01, 0.02, 0.5]])
        output = {
            "obj_rot_out": mirrored_rotvec[:, None].repeat(1, 2, 1),
            "obj_trans_out": relative_t[:, None].repeat(1, 2, 1),
        }
        targets = {"obj_rot": mirrored_rotvec, "rel_obj_trans": relative_t}
        meta = {
            "sample_name": ["id_1"],
            "obj_cls": torch.tensor([8]),
            "obj_center_cam": center,
            "do_flip": torch.tensor([True]),
        }
        result = collect_object_poses(output, targets, meta, {8: "009_gelatin_box"})
        np.testing.assert_allclose(
            result["pred_rot"][0],
            Rotation.from_rotvec(original_rotvec[0]).as_matrix(),
            atol=1e-6,
        )
        np.testing.assert_allclose(
            result["pred_trans"][0], [-0.11, 0.22, 0.8], atol=1e-6
        )
        np.testing.assert_equal(result["pred_rot"], result["gt_rot"])


if __name__ == "__main__":
    unittest.main()

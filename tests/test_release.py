"""CPU regression tests for evaluation math and checkpoint handling."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from common.eval_util import EvalUtil, calculate_fscore
from common.metrics import compute_obj_metrics_dexycb_s, rigid_align
from common.runtime import load_checkpoint
from main.config import Config, ROOT


class EvaluationTests(unittest.TestCase):
    def test_adds_matches_pairwise_reference(self):
        torch.manual_seed(7)
        predicted = torch.randn(3, 20, 3)
        truth = torch.randn(3, 20, 3)
        reference = (
            (predicted[:, :, None] - truth[:, None])
            .norm(dim=-1)
            .min(dim=-1)
            .values.mean(dim=-1)
        )
        actual, _, _ = compute_obj_metrics_dexycb_s(predicted, truth)
        torch.testing.assert_close(actual, reference)

    def test_adds_is_invariant_to_vertex_order(self):
        torch.manual_seed(7)
        truth = torch.randn(2, 20, 3)
        predicted = truth[:, torch.randperm(20)]
        adds, _, _ = compute_obj_metrics_dexycb_s(predicted, truth)
        torch.testing.assert_close(adds, torch.zeros(2), atol=1e-6, rtol=0)

    def test_streaming_auc_matches_vertexwise_reference(self):
        rng = np.random.default_rng(7)
        truth = rng.normal(size=(4, 778, 3)).astype(np.float32)
        predicted = truth + rng.normal(scale=0.01, size=truth.shape).astype(np.float32)
        evaluator = EvalUtil(778)
        for a, b in zip(truth, predicted):
            evaluator.feed(a, np.ones(778), b)
        errors = np.linalg.norm(truth - predicted, axis=-1)
        mean, _, auc, pck, thresholds = evaluator.get_measures()
        expected_pck = (errors[..., None] <= thresholds).mean(axis=(0, 1))
        np.testing.assert_allclose(pck, expected_pck)
        self.assertAlmostEqual(mean, errors.mean(), places=7)
        self.assertAlmostEqual(auc, np.trapz(expected_pck, thresholds) / 0.05)

    def test_mesh_states_merge_without_padding_or_double_counting(self):
        a, b, combined = EvalUtil(3), EvalUtil(3), EvalUtil(3)
        truth = np.zeros((3, 3))
        for index, evaluator in enumerate((a, b)):
            pred = np.full((3, 3), 0.005 * index)
            evaluator.feed(truth, np.ones(3), pred)
            combined.feed(truth, np.ones(3), pred)
        a.load_state(a.state() + b.state())
        np.testing.assert_allclose(a.state(), combined.state())

    def test_fscore_matches_bruteforce(self):
        rng = np.random.default_rng(7)
        truth = rng.normal(size=(40, 3))
        pred = truth + 0.01
        distance = np.linalg.norm(truth[:, None] - pred[None], axis=-1)
        threshold = 0.02
        precision = (distance.min(axis=1) < threshold).mean()
        recall = (distance.min(axis=0) < threshold).mean()
        expected = 2 * precision * recall / (precision + recall)
        self.assertAlmostEqual(calculate_fscore(truth, pred, threshold)[0], expected)

    def test_alignment_recovers_similarity_transform(self):
        rng = np.random.default_rng(7)
        points = rng.normal(size=(21, 3))
        transformed = points @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]) * 1.5 + [
            1,
            2,
            3,
        ]
        np.testing.assert_allclose(
            rigid_align(points, transformed), transformed, atol=1e-6
        )


class CheckpointTests(unittest.TestCase):
    def test_original_ddp_prefix_loads_strictly(self):
        source, target = torch.nn.Linear(4, 3), torch.nn.Linear(4, 3)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoint.pth"
            torch.save(
                {
                    "network": {
                        "module." + key: value
                        for key, value in source.state_dict().items()
                    },
                    "epoch": 60,
                },
                path,
            )
            load_checkpoint(target, path)
        for key in source.state_dict():
            torch.testing.assert_close(
                source.state_dict()[key], target.state_dict()[key]
            )

    def test_incompatible_weights_fail_instead_of_silently_skipping(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.pth"
            torch.save({"network": torch.nn.Linear(5, 3).state_dict()}, path)
            with self.assertRaises(RuntimeError):
                load_checkpoint(torch.nn.Linear(4, 3), path)

    def test_relative_asset_paths_are_repository_relative(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            path.write_text(json.dumps({"dexycb_data_dir": "datasets/example"}))
            config = Config()
            config.load(path)
            self.assertEqual(Path(config.dexycb_data_dir), ROOT / "datasets/example")


if __name__ == "__main__":
    unittest.main()

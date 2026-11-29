"""Evaluation must preserve frame identity independently of GT SDF caches."""

import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile

import numpy as np

from data.dexycb import _DexYCBSamples


class DexYCBEvaluationTests(unittest.TestCase):
    def test_masks_are_read_from_labels_without_generating_cache_files(self):
        with tempfile.TemporaryDirectory() as folder:
            segmentation = np.array([[255, 8, 0, 12], [8, 255, 8, 0]], dtype=np.uint8)
            np.savez(Path(folder) / "labels.npz", seg=segmentation)
            samples = _DexYCBSamples()
            samples.root = folder
            hand, obj = samples._get_masks(
                {"label_file": "labels.npz", "ycb_ids": [8, 12], "ycb_grasp_ind": 0}
            )
            np.testing.assert_array_equal(hand, segmentation == 255)
            np.testing.assert_array_equal(obj, segmentation == 8)
            self.assertEqual(hand.dtype, np.uint8)
            self.assertEqual(
                sorted(p.name for p in Path(folder).iterdir()), ["labels.npz"]
            )

    def test_training_sdf_sampling_reads_only_original_array(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sdf.npy"
            data = np.zeros((16, 6), dtype=np.float32)
            data[:, 0] = np.arange(16)
            np.save(path, data)
            samples = _DexYCBSamples()
            samples.mode = "train"
            samples.num_samp_hand, samples.num_samp_obj = 4, 2
            samples.dist = 0.05
            samples.sdf_path_list = [str(path)]
            samples.sdf_index_list = [np.array([8, 8])]
            result = samples._get_sdf_points(0)
            self.assertEqual(result.shape, (12, 5))
            self.assertTrue(np.all(result[:4, 0] < 8))
            self.assertTrue(np.all(result[4:6, 0] >= 8))
            np.testing.assert_array_equal(np.load(path), data)
            self.assertEqual(
                sorted(p.name for p in Path(folder).iterdir()), ["sdf.npy"]
            )

    def test_evaluation_never_opens_or_resamples_training_sdf(self):
        samples = _DexYCBSamples()
        samples.mode = "evaluation"
        samples.num_samp_hand = 600
        samples.num_samp_obj = 200
        # No SDF paths/counts are supplied; neither is a valid test-frame index
        # needed to construct the auxiliary placeholders.
        with patch(
            "data.dexycb.load_sdf_mmap", side_effect=AssertionError("GT SDF read")
        ):
            result = samples._get_sdf_points(12345)
        self.assertEqual(result.shape, (800, 5))
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_array_equal(result, 0)


if __name__ == "__main__":
    unittest.main()

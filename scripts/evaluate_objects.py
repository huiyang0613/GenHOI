"""Recompute ADD/ADD-S and diameter-threshold scores from a saved pose archive."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.object_metrics import evaluate_pose_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--dataset", choices=("dexycb", "ho3d"), required=True)
    parser.add_argument(
        "--grasp-labels", type=Path, help="Trusted UniHOPE .npy label dictionary"
    )
    parser.add_argument("--require-grasp-labels", action="store_true")
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.1, 0.5])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate_pose_file(
        args.poses,
        args.models_dir,
        args.dataset,
        args.output_dir,
        args.grasp_labels,
        args.thresholds,
        args.require_grasp_labels,
    )
    for scope, groups in report["scores"].items():
        for group, values in groups.items():
            weighted = values["weighted"]
            print(
                f"{scope}/{group}: {weighted['samples']} frames; {weighted['metrics']}"
            )
    print(f"Saved {args.output_dir / 'object_results.json'}")


if __name__ == "__main__":
    main()

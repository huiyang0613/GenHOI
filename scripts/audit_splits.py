"""Report actual unseen-target separation and official-split differences."""

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from main.config import cfg
from data.dex_ycb_util import _YCB_CLASSES, S3_TEST_OBJECT_IDS, S3_VALIDATION_OBJECT_IDS


def audit_dexycb():
    records = json.loads(
        (Path(cfg.annotation_dir) / "dex_ycb_s3_merge.json").read_text()
    )
    counts, eligible = Counter(), Counter()
    frames = {"train": set(), "test": set()}
    sides = Counter()
    sdf_root = Path(cfg.fast_data_dir)
    sdf_names = []
    for split in ("sdf_data", "test"):
        sdf_names += sorted(
            name.split(".")[0]
            for name in os.listdir(sdf_root / split / "sdf_processed")
        )
    lookup = {name: i for i, name in enumerate(sdf_names)}
    sdf_index = np.load(sdf_root / "sdf_data/sdf_index_merge.npy")[::-1]
    missing_index_names = 0
    for record in records.values():
        cls = int(record["ycb_ids"][record["ycb_grasp_ind"]])
        counts[cls] += 1
        sides[record["mano_side"]] += 1
        subset = "test" if cls in S3_TEST_OBJECT_IDS else "train"
        frames[subset].add(record["color_file"])
        name = record["color_file"].split("-")[-1].split(".")[0].replace("/", "_")
        name = name[:-12] + name[-2:]
        if name not in lookup:
            missing_index_names += 1
        elif np.any(sdf_index[lookup[name]]):
            eligible[cls] += 1
    train_ids = sorted(set(counts) - set(S3_TEST_OBJECT_IDS))
    test_ids = sorted(set(counts) & set(S3_TEST_OBJECT_IDS))
    return {
        "dataset": "dexycb",
        "split_protocol": cfg.split_protocol,
        "annotation_records": len(records),
        "hand_sides": dict(sides),
        "train_objects": {str(i): _YCB_CLASSES[i] for i in train_ids},
        "test_objects": {str(i): _YCB_CLASSES[i] for i in test_ids},
        "train_test_target_overlap": sorted(set(train_ids) & set(test_ids)),
        "train_test_frame_overlap": len(frames["train"] & frames["test"]),
        "official_validation_objects_in_training": [
            i for i in S3_VALIDATION_OBJECT_IDS if i in train_ids
        ],
        "strict_official_s3_15_2_3": not any(
            i in train_ids for i in S3_VALIDATION_OBJECT_IDS
        ),
        "annotation_counts_by_target": dict(sorted(counts.items())),
        "sdf_index_eligible_counts_by_target": dict(sorted(eligible.items())),
        "sdf_index_eligible_train": sum(
            n for i, n in eligible.items() if i not in S3_TEST_OBJECT_IDS
        ),
        "sdf_index_eligible_test": sum(
            n for i, n in eligible.items() if i in S3_TEST_OBJECT_IDS
        ),
        "missing_sdf_index_names": missing_index_names,
        "official_reference": "https://github.com/NVlabs/dex-ycb-toolkit/blob/master/dex_ycb_toolkit/dex_ycb.py",
    }


def sequence_object_counts(root, mode, names):
    groups = defaultdict(list)
    for name in names:
        sequence, frame = name.split("/")
        groups[sequence].append(frame)
    counts = Counter()
    for sequence, frames in groups.items():
        objects = set()
        for frame in (frames[0], frames[-1]):
            annotation = np.load(
                root / mode / sequence / "meta" / f"{frame}.pkl", allow_pickle=True
            )
            objects.add(annotation["objName"])
        if len(objects) != 1:
            raise ValueError(
                f"Object changes within sequence {sequence}; audit every frame"
            )
        counts[next(iter(objects))] += len(frames)
    return counts


def audit_ho3d():
    root = Path(cfg.ho3d_data_dir)
    records = json.loads(
        (Path(cfg.annotation_dir) / "ho3d_train_data.json").read_text()
    )
    train = [record["seqName_id"] for record in records]
    official_train = (root / "train.txt").read_text().splitlines()
    evaluation = (root / "evaluation.txt").read_text().splitlines()
    train_objects = sequence_object_counts(root, "train", train)
    eval_objects = sequence_object_counts(root, "evaluation", evaluation)
    sdf_root = Path(cfg.ho3d_sdf_dir)
    sdf_index = np.load(sdf_root / "sdf_index.npy", allow_pickle=True).item()
    present = {path.stem for path in (sdf_root / "train/sdf_processed").glob("*.npy")}
    eligible = int(
        sum(
            name.replace("/", "_") in present
            and min(sdf_index[name.replace("/", "_")]) > 0
            for name in train
        )
    )
    unseen = sorted(set(eval_objects) - set(train_objects))
    return {
        "dataset": "ho3d",
        "split_protocol": cfg.split_protocol,
        "annotation_train_frames": len(train),
        "official_train_frames": len(official_train),
        "train_ids_match_official_v2": set(train) == set(official_train)
        and len(train) == len(set(train)),
        "eligible_training_frames": eligible,
        "excluded_training_frames": len(train) - eligible,
        "evaluation_frames": len(evaluation),
        "train_eval_frame_overlap": len(set(train) & set(evaluation)),
        "train_object_counts": dict(sorted(train_objects.items())),
        "evaluation_object_counts": dict(sorted(eval_objects.items())),
        "unseen_objects": unseen,
        "unseen_evaluation_frames": sum(eval_objects[name] for name in unseen),
        "object_count_method": "One object per HO3D sequence; first and last metadata checked",
        "checkpoint_selection": "Current best checkpoint uses seen-object evaluation ADD-S, not independent validation",
        "official_reference": "https://github.com/shreyashampali/ho3d",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("dexycb", "ho3d"), required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg.load(args.config, dataset=args.dataset)
    report = audit_dexycb() if args.dataset == "dexycb" else audit_ho3d()
    result = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result)
    print(result, end="")


if __name__ == "__main__":
    main()

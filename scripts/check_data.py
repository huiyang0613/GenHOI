"""Check DexYCB/HO3D assets without building dataset caches or downloading files."""

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from main.config import cfg
from data.dex_ycb_util import _YCB_CLASSES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--dataset", choices=("dexycb", "ho3d"), default="dexycb")
    parser.add_argument(
        "--backbone",
        choices=("dinov2", "resnet50"),
        default="dinov2",
        help="HO3D encoder",
    )
    parser.add_argument(
        "--training",
        action="store_true",
        help="Also require local pretrained BERT weights",
    )
    args = parser.parse_args()
    cfg.load(args.config, dataset=args.dataset)
    required = [
        Path(cfg.bert_model_dir) / "config.json",
        Path(cfg.bert_model_dir) / "vocab.txt",
    ]
    if args.dataset == "dexycb":
        required += [
            Path(cfg.annotation_dir) / "dex_ycb_s3_merge.json",
            Path(cfg.fast_data_dir) / "sdf_data/sdf_processed",
            Path(cfg.fast_data_dir) / "test/sdf_processed",
            Path(cfg.fast_data_dir) / "sdf_data/sdf_index_merge.npy",
            Path(cfg.image_fast_path) / "calibration",
        ]
        required += [
            Path(cfg.mano_model_dir) / f"MANO_{side}.pkl" for side in ("LEFT", "RIGHT")
        ]
        required += [
            Path(cfg.dexycb_data_dir) / "models" / name / "points.xyz"
            for name in _YCB_CLASSES.values()
        ]
    else:
        from data.ho3d import HO3D_OBJECTS

        required += [
            Path(cfg.ho3d_data_dir) / "evaluation.txt",
            Path(cfg.ho3d_data_dir) / "evaluation",
            Path(cfg.mano_model_dir) / "MANO_RIGHT.pkl",
        ]
        required += [
            Path(cfg.object_models_dir) / name / "points.xyz" for name in HO3D_OBJECTS
        ]
        if args.backbone == "dinov2":
            required.append(Path(cfg.dinov2_repo_dir) / "hubconf.py")
            if args.training:
                required.append(Path(cfg.dinov2_weights_path))
        if args.training:
            required += [
                Path(cfg.ho3d_data_dir) / "train",
                Path(cfg.ho3d_sdf_dir) / "sdf_index.npy",
                Path(cfg.ho3d_sdf_dir) / "train/sdf_processed",
                Path(cfg.annotation_dir) / "ho3d_train_data.json",
            ]
    required += [
        Path(cfg.simple_object_models_dir) / name / "textured_simple_2000.obj"
        for name in _YCB_CLASSES.values()
    ]
    missing = [path for path in required if not path.exists()]
    if args.training and not any(
        (Path(cfg.bert_model_dir) / name).exists()
        for name in ("model.safetensors", "pytorch_model.bin")
    ):
        missing.append(
            Path(cfg.bert_model_dir) / "model.safetensors (or pytorch_model.bin)"
        )
    if missing:
        raise SystemExit("Missing assets:\n" + "\n".join(str(path) for path in missing))
    print(
        f"All {len(required)} required asset paths exist. Per-frame files are checked when loading the dataset."
    )


if __name__ == "__main__":
    main()

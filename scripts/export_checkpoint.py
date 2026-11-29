"""Export an original training snapshot as portable inference weights."""

import argparse
import hashlib
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dataset", choices=("dexycb", "ho3d"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    checkpoint = torch.load(args.input, map_location="cpu", weights_only=True)
    network = {
        key.removeprefix("module."): value
        for key, value in checkpoint["network"].items()
    }
    digest = hashlib.sha256()
    with args.input.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    dataset = args.dataset or checkpoint.get("dataset", "dexycb")
    if dataset not in ("dexycb", "ho3d"):
        parser.error("Specify --dataset dexycb or ho3d for this checkpoint")
    backbone = (
        "dinov2"
        if any(key.startswith("backbone_net.dinov2.") for key in network)
        else "resnet50"
    )
    exported = {
        "network": network,
        "epoch": checkpoint["epoch"],
        "format_version": 1,
        "dataset": dataset,
        "split": "s3" if dataset == "dexycb" else "official",
        "backbone": backbone,
        "source_sha256": digest.hexdigest(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    torch.save(exported, temporary)
    temporary.replace(args.output)
    print(
        f"Exported {len(network)} tensors ({args.output.stat().st_size / 1024**2:.1f} MiB): {args.output}"
    )
    print(f"Original snapshot SHA256: {digest.hexdigest()}")


if __name__ == "__main__":
    main()

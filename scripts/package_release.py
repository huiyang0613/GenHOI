"""Build a source-only archive using an explicit public-file allowlist."""

import argparse
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "README.md",
    "assets/eccv2026.svg",
    "requirements.txt",
    "environment.yml",
    ".gitignore",
]
SOURCE_DIRS = ["main", "common", "data", "scripts", "tests"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist/GenHOI-source.zip")
    args = parser.parse_args()
    files = [ROOT / item for item in FILES]
    files += [
        path
        for path in (ROOT / "configs").glob("*.json")
        if not path.name.endswith(".local.json")
    ]
    for directory in SOURCE_DIRS:
        files += [
            path
            for path in (ROOT / directory).rglob("*.py")
            if "__pycache__" not in path.parts
        ]
    for directory in ["manopth/manopth", "manopth/mano"]:
        files += [
            path
            for path in (ROOT / directory).rglob("*.py")
            if "__pycache__" not in path.parts
        ]
    files += [
        ROOT / "manopth/LICENSE",
        ROOT / "manopth/README.md",
        ROOT / "manopth/setup.py",
        ROOT / "manopth/environment.yml",
    ]
    files += [ROOT / "tool/mano_models/README.md"]
    if (ROOT / "LICENSE").exists():
        files.append(ROOT / "LICENSE")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(set(files)):
            archive.write(path, Path("GenHOI") / path.relative_to(ROOT))
    print(
        f"Packaged {len(set(files))} files ({args.output.stat().st_size / 1024:.1f} KiB): {args.output}"
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build a portable, isolated PyTorch runtime archive for MangaScale.

The base application never imports from the build machine's Python. This
script copies a standalone CPython installation, the reference packages and
the small worker into one deterministic ZIP.

Example:
  py -3 scripts/build-runtime.py \
    --base-python C:/Python312 \
    --site-packages .venv/Lib/site-packages \
    --out .omp/runtime-pytorch-2.7.1-cu118-win64.zip
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import zipfile
from pathlib import Path

FIXED_TIME = (2026, 1, 1, 0, 0, 0)


def copy_base(source: Path, destination: Path) -> None:
    if not (source / "python.exe").is_file():
        raise SystemExit(f"no python.exe under {source}")
    shutil.copytree(
        source,
        destination,
        ignore=shutil.ignore_patterns(
            "site-packages", "__pycache__", "*.pyc", "*.pdb", "*.lib"
        ),
    )


def copy_site_packages(source: Path, destination: Path) -> None:
    """Keep only files the worker can load.

    Static libraries, headers, tests and the ONNX Python packages are build
    artifacts, not part of the PyTorch worker. The runtime is still isolated:
    imports are checked by the worker before a run starts.
    """
    def ignored(directory: str, names: list[str]) -> set[str]:
        current = Path(directory)
        skipped: set[str] = set()
        for name in names:
            path = current / name
            if name in {"__pycache__", "include", "onnx", "onnxruntime"}:
                skipped.add(name)
            elif name.endswith((".pyc", ".pdb", ".lib")):
                skipped.add(name)
            elif path.is_file() and path.suffix == ".lib":
                skipped.add(name)
        return skipped

    shutil.copytree(source, destination, ignore=ignored)


def add_tree(archive: zipfile.ZipFile, root: Path, prefix: str) -> None:
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        if any(part in {"__pycache__", ".git"} for part in Path(relative).parts):
            continue
        info = zipfile.ZipInfo(f"{prefix}/{relative}", date_time=FIXED_TIME)
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o644 << 16
        with path.open("rb") as source, archive.open(info, "w") as target:
            shutil.copyfileobj(source, target, length=1 << 20)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-python", required=True, type=Path)
    parser.add_argument("--site-packages", required=True, type=Path)
    parser.add_argument("--worker", type=Path, default=Path("compat-host/gfisr-reference.py"))
    parser.add_argument("--id", default="pytorch-cu118-win64-2.7.1")
    parser.add_argument("--version", default="2.7.1+cu118")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    if not args.site_packages.is_dir():
        raise SystemExit(f"no site-packages under {args.site_packages}")
    if not args.worker.is_file():
        raise SystemExit(f"no worker at {args.worker}")
    staging = args.out.with_suffix(".stage")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    copy_base(args.base_python, staging / "python")
    copy_site_packages(args.site_packages, staging / "site-packages")
    (staging / "worker").mkdir()
    shutil.copy2(args.worker, staging / "worker" / "gfisr-reference.py")
    import json

    (staging / "runtime.json").write_text(
        json.dumps(
            {
                "id": args.id,
                "version": args.version,
                "backend": "pytorch",
                "python": "python/python.exe",
                "worker": "worker/gfisr-reference.py",
                "site_packages": "site-packages",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".partial")
    temporary.unlink(missing_ok=True)
    with zipfile.ZipFile(
        temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True
    ) as archive:
        # Runtime root entries are written explicitly so the archive can be
        # extracted without a top-level directory.
        for path in [staging / "runtime.json", staging / "worker" / "gfisr-reference.py"]:
            info = zipfile.ZipInfo(path.relative_to(staging).as_posix(), date_time=FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, path.read_bytes())
        add_tree(archive, staging / "python", "python")
        add_tree(archive, staging / "site-packages", "site-packages")
    temporary.replace(args.out)
    shutil.rmtree(staging)
    digest = hashlib.sha256()
    with args.out.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    print(f"zip={args.out}")
    print(f"bytes={args.out.stat().st_size}")
    print(f"sha256={digest.hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Extract only the archived 20-sequence HPatches test split from the public release."""
from __future__ import annotations

import argparse
import math
import re
import shutil
import stat
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


REQUIRED = frozenset([f"{i}.ppm" for i in range(1, 7)] + [f"H_1_{i}" for i in range(2, 7)])


def read_split(path: Path) -> list[str]:
    seqs = path.read_text(encoding="utf-8-sig").split()
    if len(seqs) != 20 or len(set(seqs)) != 20 or any(not re.fullmatch(r"[iv]_[a-zA-Z0-9_-]+", s) for s in seqs):
        raise ValueError(f"Expected 20 distinct HPatches sequence names in {path}")
    return sorted(seqs)


def verify(out: Path, seqs: list[str]) -> None:
    actual = {p.name for p in out.iterdir() if p.is_dir()}
    if actual != set(seqs):
        raise ValueError(f"Test split mismatch at {out}: missing={set(seqs)-actual}, extra={actual-set(seqs)}")
    for seq in seqs:
        for file in REQUIRED:
            p = out / seq / file
            if p.suffix == ".ppm":
                with p.open("rb") as f:
                    if f.read(2) not in (b"P6", b"P3") or p.stat().st_size < 100:
                        raise ValueError(f"Invalid PPM: {p}")
            else:
                values = [float(x) for x in p.read_text(encoding="ascii").split()]
                if len(values) != 9 or not all(math.isfinite(v) for v in values):
                    raise ValueError(f"Invalid homography: {p}")
    print(f"Verified {len(seqs)} sequences and {5*len(seqs)} pairs at {out}")


def extract(archive: Path, out: Path, seqs: list[str]) -> None:
    if out.exists():
        verify(out, seqs)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    required = {(s, f) for s in seqs for f in REQUIRED}
    with ZipFile(archive) as z:
        files = {}
        for entry in z.infolist():
            parts = PurePosixPath(entry.filename).parts
            if entry.is_dir() or len(parts) < 2 or tuple(parts[-2:]) not in required:
                continue
            key = tuple(parts[-2:])
            if key in files or stat.S_ISLNK(entry.external_attr >> 16) or entry.file_size <= 0:
                raise ValueError(f"Unexpected archive entry: {entry.filename}")
            files[key] = entry
        if files.keys() != required:
            raise ValueError(f"Missing test files: {sorted(required-files.keys())}")
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            stage = Path(tmp) / "dataset"
            for (seq, file), entry in files.items():
                dest = stage / seq / file
                dest.parent.mkdir(parents=True, exist_ok=True)
                with z.open(entry) as src, dest.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
            verify(stage, seqs)
            stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["extract", "verify"])
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    seqs = read_split(args.splits)
    if args.action == "extract":
        if not args.archive:
            parser.error("--archive is required when extracting")
        extract(args.archive, args.out, seqs)
    else:
        verify(args.out, seqs)

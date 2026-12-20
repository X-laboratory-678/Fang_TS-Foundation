#!/usr/bin/env python3
"""Verify a clean checkout and the numerical forecasting study on CPU."""
from pathlib import Path
import argparse
import hashlib
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "v8" / "work"


def check_files():
    seen = set()
    for entry in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, path = entry.split("  ", 1)
        name = Path(path)
        if name.is_absolute() or ".." in name.parts or path in seen:
            raise ValueError("Unsafe or repeated path in SHA256SUMS")
        seen.add(path)
        file = ROOT / name
        if not file.is_file() or file.is_symlink():
            raise FileNotFoundError(path)
        digest = hashlib.sha256()
        with file.open("rb") as src:
            for block in iter(lambda: src.read(1048576), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError("File differs from release: " + path)
    if not {"v8/work/DATA_SHA256SUMS", "v8/work/reproduce.py", "README.md"} <= seen:
        raise ValueError("Incomplete release manifest")
    print("Verified", len(seen), "repository files.", flush=True)


def run(script, *args):
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    subprocess.run([sys.executable, "-I", "-B", str(script), *args], cwd=ROOT, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="Build graphics locally")
    parser.add_argument("--legacy", action="store_true", help="Run the historical checks instead")
    parser.add_argument("--out", type=Path, help="Keep recomputed tables in a new directory")
    args = parser.parse_args()
    if args.legacy:
        if args.out:
            parser.error("--out only applies to the current analysis")
        run(ROOT / "scripts" / "verify_legacy.py", *(["--plot"] if args.plot else []))
        return
    check_files()
    run(WORK / "reproduce.py", *(["--out", str(args.out.resolve())] if args.out else []))
    if args.plot:
        run(WORK / "figures.py", "--out", str(ROOT / "generated_figures"))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Verify a clean checkout and the numerical forecasting study on CPU."""
from pathlib import Path
import argparse
import hashlib
import io
import os
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "v8" / "work"
# The optional plotting entry point executes code from this exact supplement.
DATA_S1_SHA256 = "acadb62f45d68628d4d240dc4b0f938b45b19dc59e70de4a1e032ba03b0f554b"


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


def run(script, *args, env=None):
    env = dict(os.environ if env is None else env)
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    subprocess.run([sys.executable, "-I", "-B", str(script), *args], cwd=ROOT, env=env, check=True)


def draw_article(work, out):
    # S2 and S3 used the system sans-serif fallback in the submission. Keep the
    # locally supplied Arial directory for Figures 3–6 and S1 only.
    options = ["--out", str(out), "--values"]
    if os.environ.get("TSF_ARIAL_DIR"):
        run(work / "figures.py", *options, "--only", "1", "2", "3", "4", "5", "6", "S1")
        system_fonts = os.environ.copy()
        system_fonts.pop("TSF_ARIAL_DIR")
        run(work / "figures.py", *options, "--only", "S2", "S3", env=system_fonts)
    else:
        run(work / "figures.py", *options)
    print("Article figures and plotted values written to", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-s1", type=Path, metavar="ZIP",
                        help="Check against the article's Data_S1.zip and include its two additional controls")
    parser.add_argument("--plot", action="store_true",
                        help="Draw article figures with --data-s1, or the archived plots without it")
    parser.add_argument("--legacy", action="store_true", help="Run the historical checks instead")
    parser.add_argument("--out", type=Path, help="Keep recomputed tables in a new directory")
    args = parser.parse_args()
    if args.legacy:
        if args.out or args.data_s1:
            parser.error("--out and --data-s1 only apply to the current analysis")
        run(ROOT / "scripts" / "verify_legacy.py", *(["--plot"] if args.plot else []))
        return
    options = ["--out", str(args.out.resolve())] if args.out else []
    if not args.data_s1:
        check_files()
        run(WORK / "reproduce.py", *options)
        if args.plot:
            run(WORK / "figures.py", "--out", str(ROOT / "generated_figures"))
        return

    # Verify the same bytes we unpack. Never run an unknown ZIP or import from it.
    try:
        with args.data_s1.open("rb") as src:
            data = src.read(2 * 1024 * 1024)  # Bound memory if a parameter archive is supplied.
    except OSError as exc:
        parser.error(str(exc))
    if hashlib.sha256(data).hexdigest() != DATA_S1_SHA256:
        parser.error("Data S1 checksum mismatch. Supply the original, unmodified Data_S1.zip.")
    out = args.out.resolve() / "paper/figures" if args.out else ROOT / "generated_figures/paper"
    if args.plot and out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error(f"Figure directory already occupied at {out}. Use a fresh --out directory.")
    check_files()
    with tempfile.TemporaryDirectory(prefix="tsf_supplement_") as tmp:
        with zipfile.ZipFile(io.BytesIO(data)) as supplement:
            supplement.extractall(tmp)
        work = Path(tmp) / "Data_S1" / "work"
        run(WORK / "reproduce.py", *options, "--supplement-work", str(work))
        if args.plot:
            draw_article(work, out)


if __name__ == "__main__":
    main()

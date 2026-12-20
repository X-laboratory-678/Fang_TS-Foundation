"""Test both the current and the historical, separately labelled score checks."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def replay(*args):
    result = subprocess.run([sys.executable, "-I", "-B", "scripts/verify_reproducibility.py", *args],
                            cwd=ROOT, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_primary_evidence(tmp_path):
    dst = tmp_path / "recomputed"
    out = replay("--out", str(dst))
    assert "Primary forecast ensembles" in out
    assert "PASS." in out
    for table in ["matched_overall", "matched_ranks", "paired_ablation", "matched_external_tasks",
                  "replay_units", "matched_language_epochs"]:
        assert (dst / (table + ".csv")).is_file()


def test_historical_package():
    assert "Verified 12/12 checks" in replay("--legacy")

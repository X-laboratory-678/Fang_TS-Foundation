"""End-to-end reproducibility regression test invoking scripts/verify_reproducibility.py."""
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_full_reproducibility_suite():
    res = subprocess.run(
        [sys.executable, '-I', '-B', str(REPO_ROOT / 'scripts' / 'verify_reproducibility.py')],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f'Verifier failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}'
    assert 'Verified 12/12 checks' in res.stdout

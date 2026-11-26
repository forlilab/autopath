import subprocess
import sys
from pathlib import Path

TOOL = Path(__file__).parent.parent / "tools" / "compare_native_mmpbsa.py"


def _prepare(*extra):
    return subprocess.run(
        [sys.executable, str(TOOL), "prepare", "s", "missing.prmtop", "missing.nc",
         "--ligand-amber", ":1", "--ligand-mda", "resid 1", *extra],
        capture_output=True, text=True, cwd=TOOL.parent.parent,
        env={"PYTHONPATH": str(TOOL.parent.parent), "PATH": "/usr/bin:/bin"})


def test_prepare_refuses_without_acknowledgement():
    r = _prepare()
    assert r.returncode != 0 and "C1" in r.stderr


def test_acknowledgement_passes_the_gate():
    r = _prepare("--accept-unvalidated-frame")
    assert "open question C1" not in r.stderr  # fails later, on the missing files

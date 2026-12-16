"""compare_native_mmpbsa measures the geometry on the frame MMPBSA.py scores.

MMPBSA.py autoimages a solvated trajectory before stripping and does not
re-reference it afterwards for a membrane run, so the slab has to be measured
on an imaged copy. These run the tool rather than inspecting it.
"""
import os
import stat
import subprocess
import sys
from pathlib import Path

TOOL = Path(__file__).parent.parent / "tools" / "compare_native_mmpbsa.py"
ROOT = TOOL.parent.parent


def _run(path, workdir, extra=()):
    # inherit the environment: a bare one has no HOME, and the tool's imports
    # stall without it
    env = dict(os.environ, PYTHONPATH=str(ROOT), PATH=path)
    return subprocess.run(
        [sys.executable, str(TOOL), "prepare", "s", "missing.prmtop", "missing.nc",
         "--ligand-amber", ":1", "--ligand-mda", "resid 1",
         "--workdir", str(workdir), *extra],
        capture_output=True, text=True, cwd=ROOT, env=env, timeout=600)


def test_says_so_when_cpptraj_is_missing(tmp_path):
    r = _run("/usr/bin:/bin", tmp_path)
    assert r.returncode != 0
    assert "cpptraj not found" in r.stderr


def test_images_the_trajectory_before_measuring(tmp_path):
    """A stub cpptraj records the script it is handed and writes the output."""
    bin_ = tmp_path / "bin"; bin_.mkdir()
    stub = bin_ / "cpptraj"
    stub.write_text(
        "#!/bin/sh\n"
        f'cp "$2" {tmp_path}/seen.cpptraj\n'
        f'touch {tmp_path}/_autoimaged.nc\n'
        "exit 0\n")
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)

    _run(f"{bin_}:/usr/bin:/bin", tmp_path)       # fails later, on the missing prmtop

    script = (tmp_path / "seen.cpptraj").read_text()
    assert "autoimage" in script, script
    assert "trajin missing.nc" in script, script
    # imaging must happen before the trajectory is written out
    assert script.index("autoimage") < script.index("trajout"), script


def test_the_unvalidated_frame_escape_hatch_is_gone(tmp_path):
    r = _run("/usr/bin:/bin", tmp_path, ("--accept-unvalidated-frame",))
    assert r.returncode != 0
    assert "unrecognized arguments" in r.stderr

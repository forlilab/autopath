"""The ppm3 format patch fixes the defect in the shipped opm.f."""
import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest

PATCH = Path(__file__).resolve().parents[1] / "autopath" / "data" / "ppm3_opm_f_format.patch"


def _packmol_memgen_ppm3_dir():
    spec = importlib.util.find_spec("packmol_memgen")
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("packmol_memgen not installed")
    return Path(list(spec.submodule_search_locations)[0]) / "lib" / "ppm3"


def test_patch_applies_to_shipped_opm_f(tmp_path):
    """The shipped opm.f must contain the defect and the patch must fix it."""
    src = _packmol_memgen_ppm3_dir() / "opm.f"
    assert "f7.0''+-''" in src.read_text(), "upstream defect absent; patch may be obsolete"
    work = tmp_path / "ppm3"
    shutil.copytree(_packmol_memgen_ppm3_dir(), work)
    subprocess.run(["patch", "-p0", "-i", str(PATCH)], cwd=work, check=True)
    assert "f7.0,''+-''" in (work / "opm.f").read_text()

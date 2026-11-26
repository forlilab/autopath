import importlib.resources
import re
from pathlib import Path

import pytest

from autopath.ap_PLIP import ProteinLigandAnalyzer
from autopath.analysis.membrane_geometry import amber_frame_range

PDB = Path(__file__).parent / "data" / "tripeptide.pdb"
TEMPLATE = Path(importlib.resources.files("autopath")) / "data" / "mmpbsa_membrane.in"


def _filled_membrane_in(tmp_path, mctrdz, mthick):
    text = TEMPLATE.read_text()
    text = text.replace("mctrdz=SET_ME", f"mctrdz={mctrdz}")
    text = text.replace("mthick=SET_ME", f"mthick={mthick}")
    out = tmp_path / "membrane.in"
    out.write_text(text)
    return out


def _prepare(tmp_path, monkeypatch, mmpbsa_in):
    monkeypatch.chdir(tmp_path)
    ProteinLigandAnalyzer.prepare_mmgbsa_batch(
        sysname="t", prmtop=str(PDB), traj_fname=str(PDB),
        ligand_amber_selection=":1", ligand_mda_selection="resid 1",
        mmpbsa_in=str(mmpbsa_in), output_folder=str(tmp_path / "out"))
    return (tmp_path / "out" / "t_mmgbsa.in").read_text()


def test_membrane_template_reaches_the_qfile_with_both_values(tmp_path, monkeypatch):
    """Both measured numbers must survive into the written .in."""
    written = _prepare(tmp_path, monkeypatch,
                       _filled_membrane_in(tmp_path, mctrdz=0.16, mthick=37.5))
    assert re.search(r"^mctrdz=0\.16,$", written, re.M)
    assert re.search(r"^mthick=37\.5,$", written, re.M)
    assert "SET_ME" not in written


def test_membrane_pb_settings_survive_and_frames_are_set(tmp_path, monkeypatch):
    written = _prepare(tmp_path, monkeypatch,
                       _filled_membrane_in(tmp_path, mctrdz=50.0, mthick=40.0))
    for key in ("memopt=2,", "emem=4.0,", "poretype=1,"):
        assert key in written
    assert re.search(r"^startframe = 1,$", written, re.M)


def test_unfilled_template_keeps_placeholder(tmp_path, monkeypatch):
    """An unfilled template must stay loud, never become a default of 0."""
    written = _prepare(tmp_path, monkeypatch, TEMPLATE)
    assert "mctrdz=SET_ME" in written and "mthick=SET_ME" in written


def test_slice_converts_to_one_based_inclusive_and_is_written(tmp_path, monkeypatch):
    sf, ef, iv = amber_frame_range(10, 20, 2)   # 0-based frames 10,12,...,18
    assert (sf, ef, iv) == (11, 20, 2)
    monkeypatch.chdir(tmp_path)
    ProteinLigandAnalyzer.prepare_mmgbsa_batch(
        sysname="t", prmtop=str(PDB), traj_fname=str(PDB),
        ligand_amber_selection=":1", ligand_mda_selection="resid 1",
        mmpbsa_in=str(_filled_membrane_in(tmp_path, 1.0, 2.0)),
        traj_slice=(sf, ef, iv), output_folder=str(tmp_path / "out"))
    written = (tmp_path / "out" / "t_mmgbsa.in").read_text()
    assert re.search(r"^startframe = 11,$", written, re.M)
    assert re.search(r"^endframe = 20,$", written, re.M)
    assert re.search(r"^interval = 2,$", written, re.M)


@pytest.mark.parametrize("bad", [(-1, 5, 1), (5, 5, 1), (6, 5, 1), (0, 5, 0)])
def test_unconvertible_slice_rejected(bad):
    with pytest.raises(ValueError):
        amber_frame_range(*bad)


@pytest.mark.parametrize("resname", ["POP", "DOP", "DLP", "DMP", "DPP"])
def test_every_patch_lipid_is_in_both_strip_masks(tmp_path, monkeypatch, resname):
    """The template and the batch default must strip the same lipid set."""
    assert f":{resname}" in TEMPLATE.read_text()
    written = _prepare(tmp_path, monkeypatch,
                       _filled_membrane_in(tmp_path, mctrdz=0.0, mthick=40.0))
    (mask,) = [ln for ln in written.splitlines() if ln.startswith("strip_mask")]
    assert f":{resname}" in mask


def test_template_keeps_intermediate_files():
    assert re.search(r"^keep_files=1,$", TEMPLATE.read_text(), re.M)

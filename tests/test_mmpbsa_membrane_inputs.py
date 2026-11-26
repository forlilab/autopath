import importlib.resources
import re
from pathlib import Path

import pytest

from autopath.ap_PLIP import ProteinLigandAnalyzer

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

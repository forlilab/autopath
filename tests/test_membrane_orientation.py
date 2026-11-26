import os
import shutil
import stat
import sys
import urllib.request

import numpy as np
import pytest
from openmm import Vec3
from openmm.app import PDBFile, Topology, element
import openmm.unit as u

from autopath import pdb_preprocessor
from autopath.pdb_preprocessor import (
    OrientationError, orient_to_membrane, _write_ppm_input, _recover_transform,
    _find_res_lib, _ca_map, _thickness_angstrom,
)

PEPTIDE_PDB = os.path.join(os.path.dirname(__file__), "data", "membrane_peptide.pdb")


def _multi_chain_topology():
    top = Topology()
    pos = []
    for cid in "AB":
        chain = top.addChain(cid)
        for i in range(2):
            res = top.addResidue("ALA", chain)
            top.addAtom("CA", element.carbon, res)
            pos.append([0.1 * len(pos), 0.0, 0.0])
    wat = top.addResidue("HOH", top.addChain("W"))
    top.addAtom("O", element.oxygen, wat)
    pos.append([1.0, 1.0, 1.0])
    return top, np.array(pos)


def _no_fallback_ppm(monkeypatch, tmp_path):
    """Make AUTOPATH_PPM the only place a binary or res.lib can come from."""
    monkeypatch.delenv("AMBERHOME", raising=False)
    monkeypatch.setattr(pdb_preprocessor, "_packmol_memgen_dir", lambda: None)
    monkeypatch.setattr(shutil, "which", lambda _: None)


# Stand-in for immers: rotates the input 30 deg about x, shifts it by
# (0.5, -1.0, 2.0) A, appends DUM records at z = +-16. Dumps ppm.inp to
# $FAKE_PPM_DUMP and refuses a PDB that still holds water or hydrogens.
FAKE_PPM = f"""#!{sys.executable}
import sys, numpy as np
import os
open(os.environ["FAKE_PPM_DUMP"], "w").write(open("ppm.inp").read())
lines = open("ppm3tmp.pdb").read().splitlines()
assert not any("HOH" in l for l in lines)
T = np.array([0.5, -1.0, 2.0])
c, s = np.cos(np.pi / 6), np.sin(np.pi / 6)
R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
out = []
for l in lines:
    if l.startswith(("ATOM", "HETATM")):
        p = R @ np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])]) + T
        l = l[:30] + "%8.3f%8.3f%8.3f" % tuple(p) + l[54:]
    if l.startswith(("ATOM", "HETATM", "TER")):
        out.append(l)
for i, z in enumerate((16.0, -16.0)):
    out.append("HETATM%5d  O   DUM A%4d    %8.3f%8.3f%8.3f" % (i + 1, i + 1, 0, 0, z))
open("ppm3tmpout.pdb", "w").write("\\n".join(out) + "\\nEND\\n")
"""


@pytest.fixture
def fake_ppm(tmp_path, monkeypatch):
    d = tmp_path / "bin"
    d.mkdir()
    exe = d / "immers"
    exe.write_text(FAKE_PPM)
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    (d / "res.lib").write_text("x\n")
    _no_fallback_ppm(monkeypatch, tmp_path)
    monkeypatch.setenv("AUTOPATH_PPM", str(exe))
    monkeypatch.setenv("FAKE_PPM_DUMP", str(tmp_path / "ppm.inp.dump"))
    return exe


def _two_chain_peptide(path):
    """The peptide with its second half relabelled chain B."""
    out = []
    for line in open(PEPTIDE_PDB):
        if line.startswith("ATOM") and line[17:20] not in ("HOH", "WAT") \
                and int(line[22:26]) > 30:
            line = line[:21] + "B" + line[22:]
        out.append(line)
    open(path, "w").write("".join(out))
    return str(path)


def test_raises_when_ppm_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOPATH_PPM", str(tmp_path / "nonexistent"))
    monkeypatch.setattr(shutil, "which", lambda _: None)
    monkeypatch.delenv("AMBERHOME", raising=False)
    monkeypatch.setattr(pdb_preprocessor, "_packmol_memgen_dir", lambda: None)
    with pytest.raises(OrientationError, match="PPM"):
        orient_to_membrane(PEPTIDE_PDB, str(tmp_path / "out.pdb"))


def test_raises_on_empty_res_lib(tmp_path, monkeypatch):
    """Fortran creates a missing res.lib empty and PPM then exits 0 on no data."""
    d = tmp_path / "ppmdir"
    d.mkdir()
    exe = d / "immers"
    exe.write_text("#!/bin/sh\nexit 0\n")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    (d / "res.lib").write_text("")
    assert (d / "res.lib").stat().st_size == 0
    _no_fallback_ppm(monkeypatch, tmp_path)
    monkeypatch.setenv("AUTOPATH_PPM", str(exe))
    with pytest.raises(OrientationError, match="res.lib"):
        orient_to_membrane(PEPTIDE_PDB, str(tmp_path / "out.pdb"))


def test_find_res_lib_accepts_non_empty(tmp_path, monkeypatch):
    _no_fallback_ppm(monkeypatch, tmp_path)
    (tmp_path / "res.lib").write_text("data\n")
    assert _find_res_lib(str(tmp_path / "immers")) == str(tmp_path / "res.lib")


def test_ppm_input_carries_every_chain(tmp_path):
    """A receptor split across chains must reach PPM whole."""
    top, pos = _multi_chain_topology()
    chains = _write_ppm_input(top, pos, str(tmp_path / "in.pdb"))
    assert chains == ["A", "B"]
    assert "HOH" not in (tmp_path / "in.pdb").read_text()


def test_rejects_bad_n_term():
    with pytest.raises(ValueError):
        orient_to_membrane("x.pdb", "y.pdb", n_term="sideways")


def _write_ca(path, xyz_nm, shift=0.0):
    with open(path, "w") as fh:
        for i, p in enumerate(np.asarray(xyz_nm) * 10.0):
            fh.write("ATOM  %5d  CA  ALA A%4d    %8.3f%8.3f%8.3f  1.00  0.00           C\n"
                     % (i + 1, i + 1, *p))


def _rot_x(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def test_recover_transform_rigid(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(30, 3))
    R = _rot_x(40.0)
    y = x @ R.T + np.array([0.3, -0.2, 0.5])
    _write_ca(tmp_path / "a.pdb", x)
    _write_ca(tmp_path / "b.pdb", y)
    rot, trans, rmsd = _recover_transform(str(tmp_path / "a.pdb"), str(tmp_path / "b.pdb"))
    np.testing.assert_allclose(rot, R, atol=1e-3)
    np.testing.assert_allclose(trans, [0.3, -0.2, 0.5], atol=1e-3)


def test_recover_transform_rejects_mirror(tmp_path):
    x = np.random.default_rng(1).normal(size=(30, 3))
    _write_ca(tmp_path / "a.pdb", x)
    _write_ca(tmp_path / "b.pdb", x * np.array([1, 1, -1]))
    with pytest.raises(OrientationError):
        _recover_transform(str(tmp_path / "a.pdb"), str(tmp_path / "b.pdb"))


def test_recover_transform_rejects_bent(tmp_path):
    x = np.random.default_rng(2).normal(size=(30, 3))
    y = x.copy()
    y[15:] += 0.5
    _write_ca(tmp_path / "a.pdb", x)
    _write_ca(tmp_path / "b.pdb", y)
    with pytest.raises(OrientationError, match="rigid"):
        _recover_transform(str(tmp_path / "a.pdb"), str(tmp_path / "b.pdb"))


def test_recover_transform_rejects_too_few_ca(tmp_path):
    x = np.random.default_rng(3).normal(size=(5, 3))
    _write_ca(tmp_path / "a.pdb", x)
    _write_ca(tmp_path / "b.pdb", x)
    with pytest.raises(OrientationError, match="CA"):
        _recover_transform(str(tmp_path / "a.pdb"), str(tmp_path / "b.pdb"))


def test_orient_applies_recovered_transform(tmp_path, fake_ppm):
    out = tmp_path / "oriented.pdb"
    src_pdb = _two_chain_peptide(tmp_path / "two.pdb")
    res = orient_to_membrane(src_pdb, str(out), work_dir=str(tmp_path / "w"))
    # Both chains must reach PPM, not just the first.
    assert (tmp_path / "ppm.inp.dump").read_text().split("\n")[-2] == "A,B"
    assert res["applied"] is True
    assert res["thickness_A"] == pytest.approx(32.0)
    assert res["tilt_deg"] == pytest.approx(30.0, abs=0.1)
    np.testing.assert_allclose(res["rotation"], _rot_x(30.0), atol=1e-3)
    # translation is reported in A.
    np.testing.assert_allclose(res["translation"], [0.5, -1.0, 2.0], atol=0.02)
    text = out.read_text()
    assert "DUM" not in text
    # Everything in the input moves, not just protein: water is kept.
    src = PDBFile(src_pdb)
    dst = PDBFile(str(out))
    assert dst.topology.getNumAtoms() == src.topology.getNumAtoms()
    moved = np.array(dst.positions.value_in_unit(u.nanometer))
    expect = np.array(src.positions.value_in_unit(u.nanometer)) @ np.array(res["rotation"]).T \
        + np.array(res["translation"]) / 10.0
    np.testing.assert_allclose(moved, expect, atol=2e-3)
    assert not any(l.startswith("CRYST1") for l in text.splitlines())


def test_already_upright_still_writes_the_output(tmp_path, fake_ppm, monkeypatch):
    # Rotation-free stand-in: the oriented copy is the input itself.
    exe = fake_ppm
    exe.write_text(FAKE_PPM.replace("np.pi / 6", "0.0").replace("+ T\n", "\n"))
    out = tmp_path / "oriented.pdb"
    res = orient_to_membrane(PEPTIDE_PDB, str(out), work_dir=str(tmp_path / "w"))
    assert res["applied"] is False
    src = PDBFile(PEPTIDE_PDB)
    dst = PDBFile(str(out))  # a stale or missing file must never stand in for it
    np.testing.assert_allclose(np.array(dst.positions.value_in_unit(u.nanometer)),
                               np.array(src.positions.value_in_unit(u.nanometer)), atol=2e-3)


def test_peripheral_protein_refused(tmp_path, fake_ppm):
    fake_ppm.write_text(f"#!/bin/sh\necho 'Peripheral protein'\n")
    with pytest.raises(OrientationError, match="peripheral"):
        orient_to_membrane(PEPTIDE_PDB, str(tmp_path / "o.pdb"), work_dir=str(tmp_path / "w"))


def test_no_output_is_error(tmp_path, fake_ppm):
    fake_ppm.write_text("#!/bin/sh\nexit 0\n")
    with pytest.raises(OrientationError, match="no output"):
        orient_to_membrane(PEPTIDE_PDB, str(tmp_path / "o.pdb"), work_dir=str(tmp_path / "w"))


def test_missing_dum_is_error(tmp_path, fake_ppm):
    fake_ppm.write_text(FAKE_PPM.replace("HETATM%5d  O   DUM", "HETATM%5d  O   XXX"))
    with pytest.raises(OrientationError, match="DUM"):
        orient_to_membrane(PEPTIDE_PDB, str(tmp_path / "o.pdb"), work_dir=str(tmp_path / "w"))


def test_thickness_from_real_ppm_output():
    """Truncated 54-column DUM records from a genuine immers run."""
    sample = os.path.join(os.path.dirname(__file__), "data", "ppm_output_sample.pdb")
    assert _thickness_angstrom(sample) == pytest.approx(32.2, abs=0.01)


def _dum_file(path, zs, tail=""):
    with open(path, "w") as fh:
        for i, z in enumerate(zs):
            fh.write("HETATM%5d  N   DUM x%4d    %8.3f%8.3f%8.3f%s\n" % (i + 1, i + 1, 0, 0, z, tail))
    return str(path)


def test_thickness_needs_both_planes(tmp_path):
    with pytest.raises(OrientationError, match="both sides"):
        _thickness_angstrom(_dum_file(tmp_path / "d.pdb", [16.1, 16.1]))


def test_unreadable_dum_z_field_raises(tmp_path):
    p = tmp_path / "d.pdb"
    # z field (columns 47-54) is cut mid-number: "16.1." does not parse
    line = "HETATM    1  N   DUM x   1    " + "   0.000   0.000" + "   16.1.\n"
    assert line[46:54].strip() == "16.1."
    p.write_text(line)
    with pytest.raises(OrientationError, match="unreadable PPM DUM record"):
        _thickness_angstrom(str(p))


def test_ca_map_ignores_calcium_ion(tmp_path):
    p = tmp_path / "c.pdb"
    p.write_text("HETATM    1 CA    CA A   1       1.000   2.000   3.000\n"
                 "ATOM      2  CA  ALA A   2       1.000   2.000   3.000\n")
    assert list(_ca_map(str(p))) == [("A", "2", " ")]


def _fetch(url, path):
    if not (os.path.isfile(path) and os.path.getsize(path) > 0):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(path, "wb") as f:
                f.write(r.read())
        except Exception as exc:
            pytest.skip(f"fetch failed {url}: {exc}")
    return path


def _require_ppm():
    exe = pdb_preprocessor._find_ppm()
    if exe is None:
        pytest.skip("no working immers; set AUTOPATH_PPM")


@pytest.mark.slow
def test_orients_a_real_membrane_protein(tmp_path):
    """Requires a built PPM in AUTOPATH_PPM. Deposited 7-TM GPCR from the RCSB."""
    _require_ppm()
    pdb = _fetch("https://files.rcsb.org/download/1U19.pdb", str(tmp_path / "1u19.pdb"))
    out = orient_to_membrane(pdb, str(tmp_path / "oriented.pdb"), work_dir=str(tmp_path))
    assert 25.0 < out["thickness_A"] < 40.0


# Largest PPM-vs-OPM normal error accepted; the worst benchmark entry is ~12 deg.
OPM_TOL_DEG = 15.0


@pytest.mark.slow
@pytest.mark.parametrize("pid", ["1u19", "7nqk", "1okc", "1qjp"])
def test_matches_opm_published(tmp_path, pid):
    """Needs network (RCSB and OPM downloads); fails or skips offline.

    Normal found from the deposited structure vs OPM's published frame.

    The reference is an external superposition onto OPM's own coordinates, so this
    checks the recovered rotation is right, not just self-consistent.
    """
    _require_ppm()
    rcsb = _fetch(f"https://files.rcsb.org/download/{pid.upper()}.pdb", str(tmp_path / "r.pdb"))
    opm = _fetch(f"https://opm-assets.storage.googleapis.com/pdb/{pid}.pdb", str(tmp_path / "o.pdb"))
    a, b = _ca_map(rcsb), _ca_map(opm)
    shared = sorted(set(a) & set(b))
    assert len(shared) >= 30
    x = np.array([a[k] for k in shared])
    y = np.array([b[k] for k in shared])
    R = pdb_preprocessor._kabsch_rotation(x, y)          # deposited -> OPM frame
    resid = np.sqrt((((x - x.mean(0)) @ R.T - (y - y.mean(0))) ** 2).sum(1).mean())
    assert resid < 0.2
    truth = R.T @ np.array([0.0, 0.0, 1.0])

    res = orient_to_membrane(rcsb, str(tmp_path / "oriented.pdb"), work_dir=str(tmp_path))
    found = np.array(res["rotation"]).T @ np.array([0.0, 0.0, 1.0])
    err = np.degrees(np.arccos(min(1.0, abs(float(found @ truth)))))
    assert err < OPM_TOL_DEG

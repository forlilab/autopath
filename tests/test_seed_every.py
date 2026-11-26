"""seed_every: periodic, loadable, staggered restart states."""
import numpy as np
import openmm
import openmm.app as app
import openmm.unit as unit
import pytest

import autopath.vanilla_md as vm

DT_PS = 0.004


def _tiny_md(tmp_path, monkeypatch):
    monkeypatch.setattr(vm, "add_reporters", lambda *a, **k: None)
    top = app.Topology()
    chain = top.addChain()
    for i in range(3):
        res = top.addResidue("ALA", chain)
        top.addAtom("CA", app.element.carbon, res)
    top.setPeriodicBoxVectors(np.eye(3) * 3.0 * unit.nanometers)
    pos = [openmm.Vec3(1.0, 1.0, 1.0), openmm.Vec3(1.15, 1.0, 1.0),
           openmm.Vec3(2.0, 2.0, 2.0)] * unit.nanometers
    pdb = tmp_path / "s.pdb"
    with open(pdb, "w") as f:
        app.PDBFile.writeFile(top, pos, f)
    system = openmm.System()
    system.setDefaultPeriodicBoxVectors(*(np.eye(3) * 3.0 * unit.nanometers))
    for _ in range(3):
        system.addParticle(12.0)
    bond = openmm.HarmonicBondForce()
    bond.addBond(0, 1, 0.15, 1000.0)
    system.addForce(bond)
    md = vm.VanillaMD(system=system, topology=top, timestep=DT_PS, out_dir=str(tmp_path),
                      platform="Reference", verbose=0)
    return md, str(pdb)


def _load(path):
    return openmm.XmlSerializer.deserialize(path.read_text())


def _names(tmp_path):
    return sorted(p.name for p in tmp_path.glob("MD_t_seed_*.xml"))


def test_seed_every_writes_one_state_per_interval(tmp_path, monkeypatch):
    md, pdb = _tiny_md(tmp_path, monkeypatch)
    md.run(pdb_file=pdb, run_id="t", MD_time=0.004, seed_every=0.001)
    assert _names(tmp_path) == [f"MD_t_seed_0{i}.xml" for i in (1, 2, 3, 4)]


def test_seeds_are_staggered_in_time_and_conformation(tmp_path, monkeypatch):
    md, pdb = _tiny_md(tmp_path, monkeypatch)
    md.run(pdb_file=pdb, run_id="t", MD_time=0.004, seed_every=0.001)
    states = [_load(tmp_path / n) for n in _names(tmp_path)]
    times = [s.getTime().value_in_unit(unit.picosecond) for s in states]
    assert times == pytest.approx([1.0, 2.0, 3.0, 4.0])
    pos = [s.getPositions(asNumpy=True).value_in_unit(unit.nanometer) for s in states]
    for a, b in zip(pos, pos[1:]):
        assert not np.allclose(a, b, atol=1e-6)
    # last seed is the end state
    end = _load(tmp_path / "MD_t_checkpoint.xml").getPositions(asNumpy=True)
    assert np.allclose(pos[-1], end.value_in_unit(unit.nanometer))


def test_seeds_are_loadable_against_the_saved_system(tmp_path, monkeypatch):
    """A seed must round-trip through run(state_file=...) with no stale parameters."""
    md, pdb = _tiny_md(tmp_path, monkeypatch)
    md.run(pdb_file=pdb, run_id="t", MD_time=0.004, seed_every=0.001)
    seed = tmp_path / "MD_t_seed_02.xml"
    ref = _load(seed).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    far = _load(tmp_path / "MD_t_seed_04.xml").getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    system = openmm.XmlSerializer.deserialize((tmp_path / "MD_t_system.xml").read_text())
    md2 = vm.VanillaMD(system=system, topology=md.topology, timestep=DT_PS,
                       out_dir=str(tmp_path / "r"), platform="Reference", verbose=0)
    md2.run(state_file=str(seed), run_id="r", MD_time=0.000004)  # one step
    out = app.PDBFile(str(tmp_path / "r" / "MD_r.pdb")).getPositions(asNumpy=True)
    out = out.value_in_unit(unit.nanometer)
    assert np.abs(out - ref).max() < 0.05           # started from seed_02
    assert np.abs(out - far).max() > np.abs(out - ref).max()


def test_remainder_gets_no_extra_seed(tmp_path, monkeypatch):
    md, pdb = _tiny_md(tmp_path, monkeypatch)
    md.run(pdb_file=pdb, run_id="t", MD_time=0.0025, seed_every=0.001)
    assert _names(tmp_path) == ["MD_t_seed_01.xml", "MD_t_seed_02.xml"]
    t = _load(tmp_path / "MD_t_checkpoint.xml").getTime().value_in_unit(unit.picosecond)
    assert t == pytest.approx(2.5)                   # full duration still run


def test_default_writes_no_seeds(tmp_path, monkeypatch):
    md, pdb = _tiny_md(tmp_path, monkeypatch)
    md.run(pdb_file=pdb, run_id="t", MD_time=0.004)
    assert _names(tmp_path) == []


# Each case is checked on its own: negative has no incidental failure (an
# unvalidated run would silently write no seeds), so only validation catches it.
@pytest.mark.parametrize("bad", [0, -0.001, 1e-9], ids=["zero", "negative", "sub_step"])
def test_bad_seed_every_raises(tmp_path, monkeypatch, bad):
    md, pdb = _tiny_md(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="at least one timestep"):
        md.run(pdb_file=pdb, run_id="t", MD_time=0.004, seed_every=bad)

"""Restraint selections must see the PDB's own residue numbering and chain IDs.

Pinned bug. ``Equilibration.run`` built its MDAnalysis Universe from the OpenMM
``PDBFile`` object instead of the file path. The OpenMM converter rebuilds the
topology and renumbers residues from 1 and chains to ``0``, ``1``, ..., so any
protocol component selecting by ``resid`` or ``segid`` matched no atoms. The run
only logged a warning, and components written as ``not (...)`` exclusions lost
their exclusion, silently folding those atoms back into the other components.
"""

import json

import pytest

openmm = pytest.importorskip("openmm")

import openmm.unit as openmmunit
from openmm import System, Vec3
from openmm.app import PDBFile

import autopath.equilibration as equilibration
from autopath.equilibration import Equilibration

# Residue numbers and chain IDs here are the point: the OpenMM converter
# rewrites them to 1/2 and '0'/'1'.
PDB = """\
CRYST1   60.000   60.000   60.000  90.00  90.00  90.00 P 1           1
ATOM      1  N   ALA A 183       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ALA A 183       1.500   0.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A 183       3.000   0.000   0.000  1.00  0.00           C
ATOM      4  N   ALA B 500       5.000   0.000   0.000  1.00  0.00           N
ATOM      5  CA  ALA B 500       6.500   0.000   0.000  1.00  0.00           C
END
"""

PROTOCOL = {
    "components_lookup": {
        "chain_a": "segid A",
        "far_resid": "resid 500",
        "rest": "all and not (segid A or resid 500)",
    },
    "minimization": [{"name": "Stage 1", "forces": [10.0, 10.0, 10.0]}],
    "warmup": {"forces": [10.0, 10.0, 10.0], "T_initial": 290.0, "T_final": 300.0,
               "T_step": 10.0, "npt_flag": False, "nsteps": 2, "stepsize": 0.001},
    "equilibration": [{"name": "Stage 1", "forces": [5.0, 5.0, 5.0],
                       "npt_flag": False, "nsteps": 2, "stepsize": 0.001}],
}


def test_restraint_selections_use_pdb_numbering(tmp_path, monkeypatch):
    pdb_file = tmp_path / "system.pdb"
    pdb_file.write_text(PDB)
    protocol = tmp_path / "protocol.json"
    protocol.write_text(json.dumps(PROTOCOL))

    topology = PDBFile(str(pdb_file)).topology
    system = System()
    system.setDefaultPeriodicBoxVectors(Vec3(6, 0, 0) * openmmunit.nanometer,
                                        Vec3(0, 6, 0) * openmmunit.nanometer,
                                        Vec3(0, 0, 6) * openmmunit.nanometer)
    for _ in topology.atoms():
        system.addParticle(12.0 * openmmunit.dalton)

    selected = {}
    orig = equilibration.add_component_restraint

    def spy(syst, spec, positions, topology, idx, force_name, force_group):
        selected[force_name] = sorted(int(i) for i in idx)
        return orig(syst, spec, positions, topology, idx, force_name, force_group)

    monkeypatch.setattr(equilibration, "add_component_restraint", spy)

    eq = Equilibration(topology, system, out_dir=str(tmp_path / "eq"),
                       restrained_minimization=False, restrained_minimization_only=True,
                       protocol_fname=str(protocol), save_freq=10,
                       platform="CPU", verbose=0)
    eq.run(pdb_file=str(pdb_file), run_id="t")

    assert selected == {"k_chain_a": [0, 1, 2], "k_far_resid": [3, 4], "k_rest": []}

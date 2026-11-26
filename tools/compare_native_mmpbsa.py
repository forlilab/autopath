#!/usr/bin/env python
"""Native membrane MM-PBSA vs a recorded reference DeltaTOTAL.

``prepare``: measure mctrdz/mthick in the frame of the raw trajectory, fill the
membrane template and write the sbatch qfile via ``prepare_mmgbsa_batch``.
Submit the printed batch script yourself; nothing is run here.

``diff``: parse the finished ``FINAL_RESULTS_mmpbsa.dat`` and compare its
DELTA TOTAL with the reference value.

This tool measures mctrdz on the raw, uncentred trajectory, so no receptor
selection is passed: mctrdz is the absolute box-frame z. That is only right
for a trajectory that is not centred on the receptor.

BLOCKED (C1): MMPBSA.py does not score the raw frame. With a solvated prmtop
(always the case here) make_trajs.py autoimages before stripping
(MMPBSA_mods/make_trajs.py:61-66), and rms() returns early when memopt != 0
(make_trajs.py:735-740), so nothing re-references the coordinates. The
measured mctrdz is therefore not established as the scored frame. ``prepare``
refuses unless --accept-unvalidated-frame is given.
"""
import argparse
import os
import sys

import MDAnalysis as mda

import autopath

from autopath.ap_PLIP import ProteinLigandAnalyzer

try:
    from autopath.analysis.membrane_geometry import (DEFAULT_LIPID_SELECTION,
                                                     amber_frame_range,
                                                     measure_membrane_geometry)
except ImportError:
    sys.exit("autopath.analysis.membrane_geometry not importable: the installed autopath "
             "predates it. Run from the worktree root with PYTHONPATH=$PWD "
             "(the branch that contains autopath/analysis/membrane_geometry.py).")

TEMPLATE = os.path.join(os.path.dirname(autopath.__file__), "data", "mmpbsa_membrane.in")


def prepare(a):
    if not a.accept_unvalidated_frame:
        sys.exit("refusing to prepare: open question C1. MMPBSA.py scores an "
                 "autoimaged frame (make_trajs.py:61-66, no RMS fit afterwards "
                 "with memopt != 0, make_trajs.py:735-740), so no mctrdz measured "
                 "on the raw trajectory is established as correct and the energies "
                 "would be plausible but unvalidated. Resolve it with a keep_files=1 "
                 "run, or pass --accept-unvalidated-frame to proceed knowingly.")
    u = mda.Universe(a.prmtop, a.traj)
    frames, amber = None, None
    if a.slice:
        try:
            amber = amber_frame_range(*a.slice)
        except ValueError as e:
            sys.exit(str(e))
        frames = slice(*a.slice)
        print("geometry 0-based frames:", list(range(len(u.trajectory)))[frames])
        print("MMPBSA startframe/endframe/interval (1-based, inclusive):", amber)
    geo = measure_membrane_geometry(u, lipid_selection=a.lipid_selection, frames=frames)
    print(f"box-frame geometry over {geo['n_frames']} frames: {geo}")
    with open(TEMPLATE) as f:
        text = f.read()
    text = text.replace("mctrdz=SET_ME", f"mctrdz={geo['mctrdz_A']:.2f}")
    text = text.replace("mthick=SET_ME", f"mthick={geo['mthick_A']:.2f}")
    filled = os.path.join(a.workdir, f"{a.sysname}_filled.in")
    os.makedirs(a.workdir, exist_ok=True)
    with open(filled, "w") as f:
        f.write(text)
    batch = ProteinLigandAnalyzer.prepare_mmgbsa_batch(
        sysname=a.sysname, prmtop=a.prmtop, traj_fname=a.traj,
        ligand_amber_selection=a.ligand_amber, ligand_mda_selection=a.ligand_mda,
        strip_amber_selection=a.strip, mmpbsa_in=filled,
        traj_slice=amber,
        output_folder=os.path.join(a.workdir, a.sysname))
    print(f"submit with: bash {batch}")


def diff(a):
    df = ProteinLigandAnalyzer.parse_mmpbsa_differences_table(a.results)
    row = df[df.Component == "DELTA TOTAL"]
    if row.empty:
        sys.exit("no 'DELTA TOTAL' row in results")
    native = float(row.Average.iloc[0])
    d = native - a.reference
    ok = abs(d) <= a.tol
    print(f"native {native:.2f}  reference {a.reference:.2f}  diff {d:+.2f} "
          f"kcal/mol  tol {a.tol}  -> {'ACCEPT' if ok else 'REJECT'}")
    sys.exit(0 if ok else 1)


p = argparse.ArgumentParser(description=__doc__)
s = p.add_subparsers(dest="cmd", required=True)
q = s.add_parser("prepare", help="defaults (--strip, --lipid-selection) assume POPC (resname POP/DOP/DLP/DMP/DPP)")
q.add_argument("sysname"); q.add_argument("prmtop"); q.add_argument("traj")
q.add_argument("--ligand-amber", required=True)
q.add_argument("--ligand-mda", required=True)
q.add_argument("--strip", default=":POP:DOP:DLP:DMP:DPP:HOH:WAT:NA:CL:K:MG")
q.add_argument("--lipid-selection", default=DEFAULT_LIPID_SELECTION)
q.add_argument("--slice", type=int, nargs=3, metavar=("START", "END", "STEP"),
               help="0-based, end-exclusive (Python); converted to 1-based inclusive for MMPBSA.py")
q.add_argument("--workdir", default=".")
q.add_argument("--accept-unvalidated-frame", action="store_true",
               help="proceed although the frame MMPBSA.py scores is unvalidated (C1)")
q.set_defaults(f=prepare)
q = s.add_parser("diff")
q.add_argument("results", help="FINAL_RESULTS_mmpbsa.dat")
q.add_argument("--reference", type=float, required=True, help="reference DELTA TOTAL, kcal/mol")
q.add_argument("--tol", type=float, required=True, help="accepted |diff|, kcal/mol")
q.set_defaults(f=diff)

if __name__ == "__main__":
    a = p.parse_args()
    a.f(a)

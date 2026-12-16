#!/usr/bin/env python
"""Native membrane MM-PBSA vs a recorded reference DeltaTOTAL.

``prepare``: measure mctrdz/mthick in the frame MMPBSA.py will score, fill the
membrane template and write the sbatch qfile via ``prepare_mmgbsa_batch``.
Submit the printed batch script yourself; nothing is run here.

``diff``: parse the finished ``FINAL_RESULTS_mmpbsa.dat`` and compare its
DELTA TOTAL with the reference value.

The geometry is measured on an autoimaged copy of the trajectory, not on the
input. Given a solvated prmtop, MMPBSA.py autoimages before stripping
(MMPBSA_mods/make_trajs.py:61-66) and never re-references afterwards when
memopt != 0 (make_trajs.py:735-740), so the frame it scores is
``autoimage(input)``. Measured on a raw membrane trajectory instead, the slab
can be placed half a box out, and the fitted thickness with it.

mctrdz is the lipid centre in the coordinates as they reach the solver, so no
receptor selection is passed: it is the box-frame z of the imaged frame.
"""
import argparse
import os
import shutil
import subprocess
import sys

import MDAnalysis as mda

import autopath

try:
    from autopath.analysis.membrane_geometry import (DEFAULT_LIPID_SELECTION,
                                                     amber_frame_range,
                                                     measure_membrane_geometry)
except ImportError:
    sys.exit("autopath.analysis.membrane_geometry not importable: the installed autopath "
             "predates it. Run from the worktree root with PYTHONPATH=$PWD "
             "(the branch that contains autopath/analysis/membrane_geometry.py).")

TEMPLATE = os.path.join(os.path.dirname(autopath.__file__), "data", "mmpbsa_membrane.in")


def autoimaged(prmtop, traj, workdir):
    """Write an autoimaged copy of *traj* and return its path.

    This reproduces what MMPBSA.py does to a solvated trajectory before it
    scores it, so the geometry is measured on the frame that is actually used.
    """
    os.makedirs(workdir, exist_ok=True)
    out = os.path.join(workdir, "_autoimaged.nc")
    script = os.path.join(workdir, "_autoimage.cpptraj")
    with open(script, "w") as f:
        f.write(f"parm {prmtop}\ntrajin {traj}\nautoimage\ntrajout {out}\ngo\nquit\n")
    exe = shutil.which("cpptraj") or os.path.join(os.environ.get("AMBERHOME", ""), "bin", "cpptraj")
    if not (exe and os.path.exists(exe)):
        sys.exit("cpptraj not found: needed to image the trajectory the way MMPBSA.py "
                 "will. Load AmberTools or set AMBERHOME.")
    r = subprocess.run([exe, "-i", script], capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(out):
        sys.exit(f"cpptraj autoimage failed (rc={r.returncode}):\n{r.stderr[-800:]}")
    return out


def prepare(a):
    imaged = autoimaged(a.prmtop, a.traj, a.workdir)
    u = mda.Universe(a.prmtop, imaged)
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
    print(f"geometry of the autoimaged frame over {geo['n_frames']} frames: {geo}")
    with open(TEMPLATE) as f:
        text = f.read()
    text = text.replace("mctrdz=SET_ME", f"mctrdz={geo['mctrdz_A']:.2f}")
    text = text.replace("mthick=SET_ME", f"mthick={geo['mthick_A']:.2f}")
    filled = os.path.join(a.workdir, f"{a.sysname}_filled.in")
    os.makedirs(a.workdir, exist_ok=True)
    with open(filled, "w") as f:
        f.write(text)
    from autopath.ap_PLIP import ProteinLigandAnalyzer   # slow import: pulls in ProLIF
    batch = ProteinLigandAnalyzer.prepare_mmgbsa_batch(
        sysname=a.sysname, prmtop=a.prmtop, traj_fname=a.traj,
        ligand_amber_selection=a.ligand_amber, ligand_mda_selection=a.ligand_mda,
        strip_amber_selection=a.strip, mmpbsa_in=filled,
        traj_slice=amber,
        output_folder=os.path.join(a.workdir, a.sysname))
    print(f"submit with: bash {batch}")


def diff(a):
    from autopath.ap_PLIP import ProteinLigandAnalyzer   # slow import: pulls in ProLIF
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
q.set_defaults(f=prepare)
q = s.add_parser("diff")
q.add_argument("results", help="FINAL_RESULTS_mmpbsa.dat")
q.add_argument("--reference", type=float, required=True, help="reference DELTA TOTAL, kcal/mol")
q.add_argument("--tol", type=float, required=True, help="accepted |diff|, kcal/mol")
q.set_defaults(f=diff)

if __name__ == "__main__":
    a = p.parse_args()
    a.f(a)

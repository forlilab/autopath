# MM-GBSA / MM-PBSA

`ProteinLigandAnalyzer.prepare_mmgbsa_batch` prepares an AMBER `MMPBSA.py` calculation on an AutoPath trajectory: equilibration or MD, aligned or not. Solvent is stripped and the box is not used. Each call writes:

- `<output_folder>/<name>_mmgbsa.in`;
- a SLURM job `qfiles_mmgbsa/<name>_mmgbsa.q`, which runs `ante-MMPBSA.py` and then `MMPBSA.py.MPI`;
- `run_mmgbsa_batch.sh`, which submits every job in `qfiles_mmgbsa/`.

```python
import os
from autopath.ap_PLIP import ProteinLigandAnalyzer as PLA

sys_dir, sys_name, R = os.path.abspath("runs/mysys"), "mysys", "LIG"
GB = {"HCT": (1, "mbondi"), "OBC2": (5, "mbondi2"), "GBn": (7, "bondi"), "GBn2": (8, "mbondi3")}

igb, radii = GB["GBn2"]
open("mmgbsa_GBn2.in", "w").write(open("mmgbsa_template.in").read().replace("igb=8,", f"igb={igb},"))
PLA.prepare_mmgbsa_batch(
    f"{sys_name}_GBn2",
    f"{sys_dir}/system.prmtop",
    f"{sys_dir}/equilibration/equilibration_{sys_name}_aligned.dcd",
    ligand_amber_selection=f":{R}", ligand_mda_selection=f"resname {R}",
    output_folder=os.path.abspath(f"{sys_name}/mmgbsa_GBn2"),   # the job changes into it
    mmpbsa_in="mmgbsa_GBn2.in", radii=radii,
    traj_slice=None,                  # (start, end, step), 1-based frames; None = all
    mpi_threads=32,                   # capped at the number of frames
    persistent_waters_cutoff=None,    # e.g. 0.9 keeps interfacial waters present in >= 90 % of frames
    partition="your-cpu-partition", time="0-12",
    slurm_template_fname=None,        # bundled template; copy and edit it for your cluster
)
# bash run_mmgbsa_batch.sh
```

## Input template

The template is copied through. Only the lines starting with `#startframe`, `#endframe` and `#interval` are rewritten, plus `strip_mask` when persistent waters are kept, so those lines must be present.

```text
&general
use_sander=1,
#startframe = 1,
#endframe = 100,
#interval = 1,
keep_files=0,
debug_printlevel=2,
netcdf=1,
strip_mask= ":K+:Cl-:CL:CIO:CS:IB:K:LI:MG:NA:RB:PC:PA:OL:POP:WAT:Na+:Cl-:Mg+:K+:HOH:NA:CL:K:MG"
/
&gb
igb=8,
saltcon=0.15,
/
&decomp
csv_format=1,
idecomp=1,
dec_verbose=3,
/
```

For **MM-PBSA**, replace the `&gb` block:

```text
&pb
istrng=0.15,
fillratio=4.0,
radiopt=0,
/
```

PB is much slower than GB. Drop `&decomp` unless you need per-residue terms.

## Membrane MM-PBSA

`autopath/data/mmpbsa_membrane.in` is an implicit-membrane PB template. Its `mctrdz` and `mthick` lines hold the placeholder `SET_ME`, so an unfilled template fails instead of running with a default. Fill them with measured values.

AMBER's automatic placement (`-A P`) is not supported. It masks `@P31`, and these systems name the lipid phosphorus `P`, so it selects no atoms. Always pass explicit `mctrdz` and `mthick`.

!!! danger "Blocking open question (C1): the frame `MMPBSA.py` scores is unvalidated"
    With a solvated topology (the bundled SLURM template always passes `-sp`), `MMPBSA.py` autoimages the trajectory before stripping solvent (`MMPBSA_mods/make_trajs.py:61-66`). With `memopt` set, `rms()` returns early (`make_trajs.py:735-740`), so no fit re-references the coordinates afterwards. The scored frame is therefore the autoimaged one, and neither convention below is established as the one `mctrdz` needs. A wrong `mctrdz` gives plausible, wrong energies and no warning. **Do not report membrane MM-PBSA numbers** until a run with `keep_files=1` (now the template default) has shown the frame in `_MMPBSA_complex.*`. `tools/compare_native_mmpbsa.py prepare` refuses to run without `--accept-unvalidated-frame`.

**`mctrdz` is frame-dependent: measure it on the very trajectory you give to `MMPBSA.py`.** The two conventions belong to two different trajectories:

| Trajectory given to `MMPBSA.py` | `receptor_selection` |
|---|---|
| Raw box frame (not centred on the receptor) | omit it: `mctrdz` is the absolute lipid z |
| Centred on the receptor | pass it: `mctrdz` is lipid minus receptor z |

`prepare_mmgbsa_batch` centres nothing. It uses the trajectory as given, so the example below, which hands over the raw trajectory, measures in the box frame. The same system has very different correct values in the two frames. Measured thickness outside 20-60 Å raises: a wrapped bilayer or a single-leaflet selection is not a membrane.

```python
import MDAnalysis as mda
from autopath.analysis.membrane_geometry import measure_membrane_geometry

u = mda.Universe(f"{sys_dir}/system.prmtop", traj)   # the same raw trajectory passed below
geom = measure_membrane_geometry(u)   # box frame: no receptor_selection
print(geom)   # mctrdz_A, mthick_A, n_frames

text = open("autopath/data/mmpbsa_membrane.in").read()
text = text.replace("mctrdz=SET_ME", f"mctrdz={geom['mctrdz_A']:.2f}")
text = text.replace("mthick=SET_ME", f"mthick={geom['mthick_A']:.2f}")
assert "SET_ME" not in text   # an unsubstituted placeholder must fail here, not in MMPBSA.py
open("mmpbsa_membrane.in", "w").write(text)

PLA.prepare_mmgbsa_batch(
    f"{sys_name}_memb", f"{sys_dir}/system.prmtop", traj,   # same traj as measured
    ligand_amber_selection=":301-380", ligand_mda_selection="resid 301-380",  # residue range
    mmpbsa_in="mmpbsa_membrane.in", output_folder=os.path.abspath(f"{sys_name}/mmpbsa_memb"),
)
```

If you instead centre the trajectory on the receptor first, measure that centred trajectory with `receptor_selection="protein"`.

The default lipid selection and strip masks cover the five OpenMM patch residue names (`POP`, `DOP`, `DLP`, `DMP`, `DPP`). Check that the lipid selection matches the lipid atom names in your topology. Report the geometry values next to the energies.

## Choices

| Choice | Guidance |
|---|---|
| GB model | Run `HCT`, `OBC2`, `GBn` and `GBn2` as separate jobs; which one ranks best depends on the target |
| Frames | All frames, or a window through `traj_slice` (for example the equilibration free window). Use time-spaced equilibrium frames, not cluster centroids. |
| Waters | Stripped by default. `persistent_waters_cutoff` keeps bridging waters and writes their PDB next to the results. |
| Entropy | Not computed. Add `entropy=1` to `&general` for quasi-harmonic entropy. |
| SLURM | The bundled template (`autopath/data/mmpbsa_slurm_template.q`) loads `openmpi` and `amber` modules and excludes specific nodes. Copy it, adapt it to your cluster, and pass it as `slurm_template_fname`. |

## Results

Each output folder contains `FINAL_RESULTS_mmpbsa.dat`, `FINAL_DECOMP_mmpbsa.dat` and `complex.prmtop` / `receptor.prmtop` / `ligand.prmtop`.

```python
df = PLA.parse_mmpbsa_differences_table(f"{out}/FINAL_RESULTS_mmpbsa.dat")   # Component, Average, Std_Dev, Std_Err_Mean
dG = df.loc[df.Component == "DELTA TOTAL", "Average"].item()                 # kcal/mol
dec = PLA.parse_mmpbsa_deltas_all_components(f"{out}/FINAL_DECOMP_mmpbsa.dat")
PLA.plot_mmpbsa_byresidue(dec, top_residues=10, out_dir=out)
```

`examples/02_iAnalysis/paint_mmgbsa.py` paints the per-residue energies onto the structure. `orchestrator_mmgbsa.py` prepares jobs for many systems at once.

Frames from one short run are strongly correlated, so treat MM-GBSA as a ranking descriptor and report the pose stability of the same trajectory next to it.

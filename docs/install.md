# Installation

AutoPath depends on compiled libraries (OpenMM, AmberTools, RDKit, OpenFF, PyMOL), so the environment is built with conda or micromamba from the repository's `environment.yml`. `pip install` alone is not enough.

```bash
git clone https://github.com/forlilab/autopath.git
cd autopath
micromamba env create -f environment.yml
micromamba activate autopath
pip install --no-deps -e .
```

Check the installation:

```bash
python -c "import autopath; from autopath.utils import periodic_image_report; print(autopath.__file__)"
```

## Optional dependencies

- **Espaloma:** install `espaloma` into the environment to use `lig_ff="espaloma-*"` ligand force fields.
- **molscrub:** `pip install -e ".[scrub]"` installs it, for `autopath.pdb_preprocessor.get_scrubbed_smile` (docking preparation).

## PPM `immers` (membrane orientation)

The `immers` binary shipped with AmberTools' `packmol_memgen` is broken: a missing comma in `opm.f` makes every planar-membrane run die with `Fortran runtime error: Missing comma between descriptors`, write no PDB and exit 2. Build a patched copy out of tree (nothing is written into site-packages). The script finds `packmol_memgen` with `python` from `PATH`, so activate the autopath env first, or set `PYTHON=<env>/bin/python`:

```bash
ppm=$(tools/build_ppm3.sh ~/ppm3_build) && export AUTOPATH_PPM=$ppm
```

The script sends all build output to stderr, so stdout is only the path. Do not pipe it through `tail`: the pipe hides a failed build and exports an empty `AUTOPATH_PPM`.

`gfortran` is a system requirement and is not in the micromamba env; the script fails if it is missing.

## Notes

- `environment.yml` pins `numpy < 2`. A few related pins (`mdtraj < 1.11.1`, `ml_dtypes < 0.6`) exist only because newer releases declare numpy 2.
- A GPU with CUDA or OpenCL is needed for production MD. The OpenMM platform is chosen automatically (`platform="fastest"`).
- MM-GBSA/PBSA jobs call AMBER's `ante-MMPBSA.py` and `MMPBSA.py.MPI` (from AmberTools) and MPI.
- Use one environment per project and avoid installing extra packages into it with pip: a transitive upgrade (for example to numpy 2) can break `import autopath`.

"""Elastic network over a binder's C-alpha pairs, parameterised from unbiased MD."""
from typing import List, Tuple

import numpy as np
from openmm import CustomBondForce, System

from autopath.customForces import _FG_ENM

# Bound k so superposed springs stay integrable at the package timestep.
_K_MAX = 1.0e4  # kJ/mol/nm^2
_MIN_MOTION_VAR = 1e-10  # nm^2; below this the frames carry no motion


def _ca_positions(universe, selection: str) -> np.ndarray:
    """Return (frames, n_ca, 3) C-alpha coordinates in nm."""
    ca = universe.select_atoms(f"({selection}) and name CA")
    if len(ca) == 0:
        raise ValueError(f"selection {selection!r} contains no C-alpha atoms")
    xyz = np.array([ca.positions.copy() for _ in universe.trajectory]) / 10.0
    # One frame gives zero variance, hence a maximally stiff network.
    if len(xyz) < 2:
        raise ValueError(f"need at least 2 frames to measure fluctuations, got {len(xyz)}")
    if not np.isfinite(xyz).all():
        raise ValueError("non-finite C-alpha coordinates in trajectory")
    return xyz


def measure_ca_pair_statistics(universe, selection: str) -> dict:
    """Mean and variance of every C-alpha pair distance over the trajectory.

    Parameters
    ----------
    universe : MDAnalysis.Universe
    selection : str
        MDAnalysis selection; only its C-alpha atoms are used. The trajectory
        must be whole (no PBC unwrapping is done).

    Returns
    -------
    dict
        ``i``, ``j`` (indices into the selection's C-alpha, ``i < j``),
        ``mean``, ``var`` of the pair distance in nm, and ``indices``, the
        topology atom index of each selected C-alpha.
    """
    xyz = _ca_positions(universe, selection)
    i, j = np.triu_indices(xyz.shape[1], k=1)
    d = np.linalg.norm(xyz[:, i] - xyz[:, j], axis=-1)
    ca = universe.select_atoms(f"({selection}) and name CA")
    return {"i": i, "j": j, "mean": d.mean(0), "var": d.var(0), "indices": ca.indices}


def enm_parameters(stats: dict, cutoff_nm: float = 1.0, min_seq_sep: int = 3,
                   kT_kj_mol: float = 2.494,
                   k_max: float = _K_MAX) -> Tuple[np.ndarray, ...]:
    """Spring parameters ``k = kT / var``, ``r0 = mean`` for retained pairs.

    Parameters
    ----------
    stats : dict
        Output of `measure_ca_pair_statistics`.
    cutoff_nm : float
        Keep pairs with mean distance below this.
    min_seq_sep : int
        Keep pairs with ``|j - i|`` at least this.
    kT_kj_mol : float
        Thermal energy in kJ/mol.
    k_max : float
        Upper bound on ``k`` in kJ/mol/nm^2.

    Returns
    -------
    tuple of numpy.ndarray
        ``(i, j, k, r0)``; ``k`` in kJ/mol/nm^2, ``r0`` in nm.
    """
    i, j, mean, var = (np.asarray(stats[x]) for x in ("i", "j", "mean", "var"))
    # Non-finite statistics are an error, not a pair to skip or a NaN spring.
    if not (np.isfinite(mean).all() and np.isfinite(var).all()):
        raise ValueError("non-finite mean/var in pair statistics")
    keep = (mean < cutoff_nm) & (np.abs(j - i) >= min_seq_sep)
    # No springs would let a pull run with no network at all.
    if not keep.any():
        raise ValueError(f"no C-alpha pair retained (cutoff_nm={cutoff_nm}, "
                         f"min_seq_sep={min_seq_sep}): the network would be empty")
    # Identical frames (frozen or duplicated) would give every retained pair
    # k_max; a tolerance, since float rounding leaves a tiny nonzero variance.
    if var[keep].max() < _MIN_MOTION_VAR:
        raise ValueError("all retained pair-distance variances are zero: frames carry no motion")
    with np.errstate(divide="ignore"):  # zero variance -> inf -> clipped
        k = np.minimum(kT_kj_mol / var[keep], k_max)
    return i[keep], j[keep], k, mean[keep]


def add_elastic_network(system: System, atom_indices: List[int], stats: dict,
                        i, j, k, r0, alpha: float = 1.0, force_group: int = _FG_ENM) -> int:
    """Add harmonic springs between ``atom_indices[i]`` and ``atom_indices[j]``.

    Parameters
    ----------
    system : openmm.System
        Modified in place.
    atom_indices : list of int
        System indices of the selection's C-alpha, in selection order.
    stats : dict
        The `measure_ca_pair_statistics` output the parameters came from; its
        C-alpha count must equal ``len(atom_indices)``.
    i, j, k, r0 : array-like
        Output of `enm_parameters`.
    alpha : float
        Factor applied to every ``k``; not clipped, so ``alpha > 1`` can
        exceed the bound in `enm_parameters`.
    force_group : int
        OpenMM force group of the added force.

    Returns
    -------
    int
        Number of bonds added.

    Raises
    ------
    ValueError
        If ``atom_indices`` does not match the measured C-alpha count, falls
        outside the system, or no bond would be added.
    """
    # Compare the indices themselves, not their count: a dry and a solvated
    # topology of the same system share a C-alpha count but not its numbering.
    measured = np.asarray(stats["indices"], dtype=int)
    applied = np.asarray(atom_indices, dtype=int)
    n_ca = measured.size
    if not np.array_equal(applied, measured):
        raise ValueError(f"{applied.size} atom indices for {n_ca} measured C-alpha: "
                         "measured and applied selections differ")
    if max(atom_indices) >= system.getNumParticles():
        raise ValueError("atom_indices exceed the system's particle count")
    # Per-bond parameters only: a global would be saved into State XML and fail
    # to reload against a System that no longer defines it.
    f = CustomBondForce("0.5*k*(r-r0)^2")
    f.addPerBondParameter("k")
    f.addPerBondParameter("r0")
    for a, b, kk, rr in zip(i, j, k, r0):
        f.addBond(int(atom_indices[int(a)]), int(atom_indices[int(b)]),
                  [float(kk) * alpha, float(rr)])
    f.setForceGroup(force_group)
    if f.getNumBonds() == 0:
        raise ValueError("no elastic-network bonds to add")
    system.addForce(f)
    return f.getNumBonds()


def rg_fluctuation(universe, selection: str) -> float:
    """Standard deviation of the C-alpha radius of gyration, in nm.

    The trajectory must be whole (no PBC unwrapping is done).

    Validate a network by comparing this with and without the network over
    windows of equal length. Comparing a short run against a long-run target is
    a timescale mismatch and gives a wrong scale factor.
    """
    xyz = _ca_positions(universe, selection)
    rg = np.sqrt(((xyz - xyz.mean(1, keepdims=True)) ** 2).sum(-1).mean(-1))
    return float(rg.std())

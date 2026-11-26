"""MD-derived elastic network: parameters, force construction, validator."""
import numpy as np
import pytest
import MDAnalysis as mda
from MDAnalysis.coordinates.memory import MemoryReader
from openmm import (Context, CustomBondForce, LangevinIntegrator, Platform,
                    System, Vec3)

from autopath.customForces import _FG_ENM
from autopath.pulling.enm import (_K_MAX, add_elastic_network, enm_parameters,
                                  measure_ca_pair_statistics, rg_fluctuation)

N = 10
I, J = np.array([0, 1, 2, 0, 3]), np.array([4, 6, 8, 9, 9])
K = np.array([1000.0, 2000.0, 1500.0, 500.0, 800.0])
R0 = np.array([0.8, 0.9, 0.7, 1.0, 0.6])


def _universe(frames):
    """Protein of CA atoms (one per residue, Angstrom) plus one non-CA atom."""
    frames = np.asarray(frames, dtype=np.float32)
    n = frames.shape[1]
    u = mda.Universe.empty(n + 1, n_residues=n + 1, atom_resindex=list(range(n + 1)),
                           residue_segindex=[0] * (n + 1), trajectory=True)
    u.add_TopologyAttr("name", ["CA"] * n + ["CB"])
    u.add_TopologyAttr("resname", ["ALA"] * (n + 1))
    u.add_TopologyAttr("resid", list(range(n + 1)))
    pad = np.zeros((frames.shape[0], 1, 3), dtype=np.float32)
    u.load_new(np.concatenate([frames, pad], axis=1), format=MemoryReader)
    return u


def _coords(seed=0, n=N):
    return np.random.default_rng(seed).normal(scale=6.0, size=(n, 3))


def _enm_force(system):
    return next(f for f in system.getForces() if isinstance(f, CustomBondForce))


def _system(n=N):
    s = System()
    for _ in range(n):
        s.addParticle(12.0)
    return s


def _st(indices):
    """Minimal stats carrying the measured C-alpha atom indices.

    Takes the indices themselves so a fixture cannot pair a stats dict with a
    different applied selection, which is the mismatch the code now rejects.
    """
    return {"indices": np.asarray(list(indices), dtype=int)}


def _energy(system, xyz_nm):
    ctx = Context(system, LangevinIntegrator(300, 1, 0.001),
                  Platform.getPlatformByName("Reference"))
    ctx.setPositions([Vec3(*p) for p in xyz_nm])
    return ctx.getState(getEnergy=True).getPotentialEnergy()._value


def _rotation(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))  # proper rotation, large angle


def test_k_is_kT_over_variance():
    stats = {"i": np.array([0]), "j": np.array([4]),
             "mean": np.array([0.8]), "var": np.array([0.002])}
    i, j, k, r0 = enm_parameters(stats)
    assert k[0] == pytest.approx(2.494 / 0.002)
    assert r0[0] == pytest.approx(0.8)


def test_drops_close_in_sequence_and_distant_pairs():
    stats = {"i": np.array([0, 0, 0]), "j": np.array([1, 5, 9]),
             "mean": np.array([0.38, 0.8, 1.5]), "var": np.array([0.001] * 3)}
    i, j, k, r0 = enm_parameters(stats)
    assert list(zip(i, j)) == [(0, 5)]


def test_seq_sep_boundary_is_inclusive():
    stats = {"i": np.array([0, 0]), "j": np.array([2, 3]),
             "mean": np.array([0.6, 0.6]), "var": np.array([0.001] * 2)}
    i, j, _, _ = enm_parameters(stats)
    assert list(j) == [3]


def test_zero_variance_does_not_give_infinite_k():
    stats = {"i": np.array([0, 0]), "j": np.array([4, 5]),
             "mean": np.array([0.8, 0.8]), "var": np.array([0.0, 0.002])}
    _, _, k, _ = enm_parameters(stats)
    assert np.isfinite(k[0]) and k[0] > 0
    assert k[0] <= _K_MAX


def test_k_is_bounded_and_bound_is_configurable():
    stats = {"i": np.array([0, 0]), "j": np.array([4, 5]),
             "mean": np.array([0.8, 0.8]), "var": np.array([1e-9, 0.002])}
    _, _, k, _ = enm_parameters(stats)
    assert k[0] == pytest.approx(_K_MAX) and k[1] == pytest.approx(2.494 / 0.002)
    _, _, k2, _ = enm_parameters(stats, k_max=500.0)
    assert k2[0] == pytest.approx(500.0) and k2[1] == pytest.approx(500.0)


def test_alpha_scales_k_only():
    s1, s2 = _system(), _system()
    n1 = add_elastic_network(s1, list(range(10)), _st(range(10)), I, J, K, R0, alpha=1.0)
    n2 = add_elastic_network(s2, list(range(10)), _st(range(10)), I, J, K, R0, alpha=0.5)
    assert n1 == n2 == len(I)
    for b in range(n1):
        _, _, p1 = _enm_force(s1).getBondParameters(b)
        _, _, p2 = _enm_force(s2).getBondParameters(b)
        assert p2[0] == pytest.approx(p1[0] * 0.5)
        assert p2[1] == pytest.approx(p1[1])


def test_bonds_map_through_atom_indices_with_per_bond_params_only():
    idx = list(range(100, 130, 3))[:N]  # sparse, offset indices
    s = _system(140)
    add_elastic_network(s, idx, _st(idx), I, J, K, R0)
    f = _enm_force(s)
    assert f.getNumGlobalParameters() == 0
    assert f.getNumPerBondParameters() == 2
    for b in range(len(I)):
        a, c, p = f.getBondParameters(b)
        assert (a, c) == (idx[I[b]], idx[J[b]])
        assert p[0] == pytest.approx(K[b]) and p[1] == pytest.approx(R0[b])


def test_force_group_does_not_collide():
    from autopath.customForces import _FG_FUNNEL, _FG_FLAT_BOTTOM
    assert _FG_ENM not in (_FG_FUNNEL, _FG_FLAT_BOTTOM, 14, 30, 31)
    assert not 20 <= _FG_ENM <= 29


def test_force_is_placed_in_requested_group():
    s = _system()
    add_elastic_network(s, list(range(N)), _st(range(N)), I, J, K, R0)
    assert _enm_force(s).getForceGroup() == _FG_ENM
    s = _system()
    add_elastic_network(s, list(range(N)), _st(range(N)), I, J, K, R0, force_group=7)
    assert _enm_force(s).getForceGroup() == 7


def test_energy_is_zero_at_r0_and_positive_when_deformed():
    # Place 2 atoms at exactly r0 apart: E=0; stretch by d: E=0.5*k*d^2.
    s = _system(2)
    add_elastic_network(s, [0, 1], _st([0, 1]), np.array([0]), np.array([1]),
                        np.array([400.0]), np.array([0.5]))
    assert _energy(s, [[0, 0, 0], [0.5, 0, 0]]) == pytest.approx(0.0, abs=1e-9)
    assert _energy(s, [[0, 0, 0], [0.7, 0, 0]]) == pytest.approx(0.5 * 400 * 0.2 ** 2)


def test_energy_is_invariant_under_rigid_motion():
    """Translating and rotating the whole selection must not change the ENM energy."""
    rng = np.random.default_rng(3)
    xyz = _coords(1) / 10.0  # nm; deformed relative to R0 so energy is large
    s = _system()
    add_elastic_network(s, list(range(N)), _st(range(N)), I, J, K, R0)
    e0 = _energy(s, xyz)
    assert e0 > 1.0  # non-vacuous: the reference state is strained
    R = _rotation(rng)
    assert np.linalg.norm(R - np.eye(3)) > 1.0  # large rotation
    moved = xyz @ R.T + np.array([3.0, -2.0, 5.0])
    assert _energy(s, moved) == pytest.approx(e0, rel=1e-5)
    # control: an internal deformation does change it
    bent = xyz.copy()
    bent[0] += 0.3
    assert abs(_energy(s, bent) - e0) > 1.0


def test_pair_statistics_match_numpy():
    rng = np.random.default_rng(5)
    frames = _coords(2)[None] + rng.normal(scale=0.5, size=(50, N, 3))
    st = measure_ca_pair_statistics(_universe(frames), "protein")
    iu = np.triu_indices(N, k=1)
    assert np.array_equal(st["i"], iu[0]) and np.array_equal(st["j"], iu[1])
    d = np.linalg.norm(frames[:, iu[0]] - frames[:, iu[1]], axis=-1) / 10.0  # A -> nm
    np.testing.assert_allclose(st["mean"], d.mean(0), rtol=1e-4)
    np.testing.assert_allclose(st["var"], d.var(0), rtol=1e-3)


def test_pair_statistics_use_only_selected_ca():
    frames = np.stack([_coords(0, N), _coords(1, N)])
    u = _universe(frames)
    st = measure_ca_pair_statistics(u, "resid 0:4")  # resids are 0-based here
    assert len(st["i"]) == 10 and st["j"].max() == 4


def test_rg_fluctuation_is_std_of_rg_in_nm():
    base = _coords(4)
    scales = np.array([1.0, 1.2, 0.9, 1.1])
    frames = np.stack([base * s for s in scales])
    rg = np.array([np.sqrt(((f - f.mean(0)) ** 2).sum(-1).mean()) for f in frames]) / 10.0
    assert rg_fluctuation(_universe(frames), "protein") == pytest.approx(rg.std(), rel=1e-3)


def test_single_frame_is_rejected():
    u = _universe(_coords(0)[None])
    for fn in (measure_ca_pair_statistics, rg_fluctuation):
        with pytest.raises(ValueError, match="got 1"):
            fn(u, "protein")


def test_selection_without_ca_is_rejected():
    u = _universe(np.stack([_coords(0), _coords(1)]))
    with pytest.raises(ValueError, match="no C-alpha"):
        measure_ca_pair_statistics(u, "resname XXX")


def test_nan_coordinates_and_nan_stats_are_rejected():
    frames = np.stack([_coords(0), _coords(1)])
    frames[1, 3, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        measure_ca_pair_statistics(_universe(frames), "protein")
    stats = {"i": np.array([0]), "j": np.array([4]),
             "mean": np.array([0.8]), "var": np.array([np.nan])}
    with pytest.raises(ValueError, match="non-finite"):
        enm_parameters(stats)


def test_identical_frames_are_rejected_with_distinct_message():
    frames = np.stack([_coords(0)] * 5)  # 5 frames, no motion
    stats = measure_ca_pair_statistics(_universe(frames), "protein")
    with pytest.raises(ValueError, match="no motion"):
        enm_parameters(stats)


def test_no_retained_pair_is_rejected():
    stats = {"i": np.array([0]), "j": np.array([4]),
             "mean": np.array([2.5]), "var": np.array([0.002])}
    with pytest.raises(ValueError, match="no C-alpha pair retained"):
        enm_parameters(stats)


def test_frozen_retained_set_beside_mobile_tail_is_rejected():
    stats = {"i": np.array([0, 0]), "j": np.array([4, 5]),
             "mean": np.array([0.8, 2.5]), "var": np.array([0.0, 0.5])}
    with pytest.raises(ValueError, match="no motion"):
        enm_parameters(stats)


def test_measured_indices_are_atom_indices_and_count_is_checked():
    u = _universe(np.stack([_coords(0), _coords(1)]))
    st = measure_ca_pair_statistics(u, "protein")
    assert list(st["indices"]) == list(range(N))
    with pytest.raises(ValueError, match="differ"):
        add_elastic_network(_system(50), list(range(N + 5)), st, I, J, K, R0)
    with pytest.raises(ValueError, match="exceed"):
        add_elastic_network(_system(N - 1), list(range(N)), st, I, J, K, R0)


def test_same_count_different_atoms_is_rejected():
    """A dry and a solvated topology share a C-alpha count but not its numbering."""
    u = _universe(np.stack([_coords(0), _coords(1)]))
    st = measure_ca_pair_statistics(u, "protein")
    shifted = [k + 100 for k in st["indices"]]          # same count, different atoms
    with pytest.raises(ValueError, match="differ"):
        add_elastic_network(_system(500), shifted, st, I, J, K, R0)

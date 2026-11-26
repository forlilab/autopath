import os

import autopath
import MDAnalysis as mda
import numpy as np
import pytest
from MDAnalysis.coordinates.memory import MemoryReader

from autopath.analysis.membrane_geometry import measure_membrane_geometry


def _slab_universe(lipid_z_centre=0.0, receptor_z_centre=0.0, half_thickness=18.0,
                   lipid_xy_centre=(10.0, -5.0), lipid_z_per_frame=None,
                   leaflet_spread=(0.5, 0.5)):
    """Two phosphorus leaflets (resname POP, name P) plus a small protein blob.

    ``leaflet_spread`` is the half-width of each leaflet's z spread (lower,
    upper); each leaflet's mean z stays at its plane.

    The slab is wide in x/y and thin in z, with an x/y offset distinct from z,
    so an axis mix-up changes the answer. ``lipid_z_per_frame`` gives one
    slab z centre per frame.
    """
    rng = np.random.default_rng(0)
    n_lip, n_prot = 400, 20
    lip = np.column_stack([
        rng.uniform(-30, 30, n_lip) + lipid_xy_centre[0],
        rng.uniform(-30, 30, n_lip) + lipid_xy_centre[1],
        np.r_[half_thickness * -1 + np.linspace(-leaflet_spread[0], leaflet_spread[0], n_lip // 2),
              half_thickness + np.linspace(-leaflet_spread[1], leaflet_spread[1], n_lip // 2)],
    ])
    prot = rng.normal(0, 2.0, (n_prot, 3))
    prot[:, 2] += receptor_z_centre - prot[:, 2].mean()
    zs = [lipid_z_centre] if lipid_z_per_frame is None else list(lipid_z_per_frame)
    frames = []
    for zc in zs:
        l = lip.copy()
        l[:, 2] += zc
        frames.append(np.vstack([l, prot]))
    u = mda.Universe.empty(n_lip + n_prot, n_residues=n_lip + 1,
                           atom_resindex=np.r_[np.arange(n_lip), np.full(n_prot, n_lip)],
                           trajectory=True)
    u.add_TopologyAttr("resname", ["POP"] * n_lip + ["ALA"])
    u.add_TopologyAttr("name", ["P"] * n_lip + ["CA"] * n_prot)
    u.add_TopologyAttr("masses", np.ones(n_lip + n_prot))
    u.load_new(np.array(frames, dtype=np.float32), format=MemoryReader)
    return u


def test_mctrdz_is_zero_in_the_receptor_centred_frame():
    """Centring on the receptor puts the bilayer centre near the origin."""
    u = _slab_universe(lipid_z_centre=43.0, receptor_z_centre=43.0)
    out = measure_membrane_geometry(u, receptor_selection="protein")
    assert out["mctrdz_A"] == pytest.approx(0.0, abs=0.5)


def test_mctrdz_is_absolute_without_a_receptor_selection():
    u = _slab_universe(lipid_z_centre=43.0, receptor_z_centre=43.0)
    out = measure_membrane_geometry(u)
    assert out["mctrdz_A"] == pytest.approx(43.0, abs=0.5)


def test_centred_frame_value_is_lipid_minus_receptor():
    """Offset centres expose the sign and the receptor reference."""
    u = _slab_universe(lipid_z_centre=43.0, receptor_z_centre=50.0)
    assert measure_membrane_geometry(u, receptor_selection="protein")["mctrdz_A"] == \
        pytest.approx(-7.0, abs=0.5)
    assert measure_membrane_geometry(u)["mctrdz_A"] == pytest.approx(43.0, abs=0.5)


def test_thickness_spans_the_hydrophobic_core():
    u = _slab_universe(lipid_z_centre=0.0, half_thickness=18.0)
    assert measure_membrane_geometry(u)["mthick_A"] == pytest.approx(36.0, abs=1.0)


def test_thickness_is_leaflet_mean_separation_not_extent():
    """Unequal leaflet spreads separate the mean-based estimator from min-to-max."""
    u = _slab_universe(half_thickness=18.0, leaflet_spread=(0.5, 8.0))
    # min-to-max would give 36 + 8.5
    assert measure_membrane_geometry(u)["mthick_A"] == pytest.approx(36.0, abs=0.5)


def test_default_selection_is_phosphorus_only():
    """Non-phosphorus lipid atoms must not move the leaflet means."""
    u = _slab_universe(half_thickness=18.0)
    tail = u.atoms[:20]   # lower-leaflet atoms, renamed and moved toward the core
    tail.names = "C21"
    pos = u.atoms.positions
    pos[:20, 2] += 15.0
    u.atoms.positions = pos
    assert measure_membrane_geometry(u)["mthick_A"] == pytest.approx(36.0, abs=0.5)
    assert abs(measure_membrane_geometry(u, lipid_selection="resname POP")["mthick_A"] - 36.0) > 0.5


def test_thickness_independent_of_frame_convention():
    u = _slab_universe(lipid_z_centre=43.0, receptor_z_centre=50.0, half_thickness=15.0)
    for kw in ({}, {"receptor_selection": "protein"}):
        assert measure_membrane_geometry(u, **kw)["mthick_A"] == pytest.approx(30.0, abs=1.0)


def test_averages_over_frames_and_honours_slice():
    u = _slab_universe(lipid_z_per_frame=[10.0, 20.0, 60.0], receptor_z_centre=0.0)
    out = measure_membrane_geometry(u)
    assert out["n_frames"] == 3
    assert out["mctrdz_A"] == pytest.approx(30.0, abs=0.5)
    out = measure_membrane_geometry(u, frames=slice(0, 2))
    assert out["n_frames"] == 2
    assert out["mctrdz_A"] == pytest.approx(15.0, abs=0.5)


def test_empty_lipid_selection_raises():
    """Returning 0.0 would be a plausible membrane centre and silently wrong."""
    with pytest.raises(ValueError, match="lipid"):
        measure_membrane_geometry(_slab_universe(), lipid_selection="resname NOPE")


def test_degenerate_selection_raises_instead_of_nan():
    """One atom (or all-equal z) leaves a leaflet empty; NaN would pass as a number."""
    with pytest.raises(ValueError, match="empty leaflet"):
        measure_membrane_geometry(_slab_universe(), lipid_selection="resname POP and index 0")


def test_empty_receptor_selection_raises():
    with pytest.raises(ValueError, match="receptor"):
        measure_membrane_geometry(_slab_universe(), receptor_selection="resname NOPE")


def test_empty_frame_slice_raises():
    with pytest.raises(ValueError, match="frames"):
        measure_membrane_geometry(_slab_universe(), frames=slice(5, 6))


def test_template_geometry_lines_are_fillable_and_unfilled_is_not_numeric():
    from autopath.ap_PLIP import _replace_line
    path = os.path.join(os.path.dirname(autopath.__file__), "data", "mmpbsa_membrane.in")
    lines = open(path).readlines()
    for key in ("mctrdz", "mthick"):
        (raw,) = [ln for ln in lines if ln.startswith(key)]
        with pytest.raises(ValueError):
            float(raw.split("=")[1].strip().rstrip(","))
    lines = _replace_line(lines, "mctrdz", "mctrdz=-7.00,")
    lines = _replace_line(lines, "mthick", "mthick=36.00,")
    assert "mctrdz=-7.00,\n" in lines and "mthick=36.00,\n" in lines
    assert not any("SET_ME" in ln for ln in lines)


def test_wrapped_bilayer_raises():
    # leaflets 82 A apart in the stored frame: bilayer split across the box edge
    with pytest.raises(ValueError, match="implausible membrane thickness"):
        measure_membrane_geometry(_slab_universe(half_thickness=41.0))


def test_single_leaflet_selection_raises():
    with pytest.raises(ValueError, match="implausible membrane thickness"):
        measure_membrane_geometry(_slab_universe(half_thickness=3.0))


def test_thickness_range_is_configurable():
    g = measure_membrane_geometry(_slab_universe(half_thickness=3.0),
                                  thickness_range=(1.0, 60.0))
    assert g["mthick_A"] == pytest.approx(6.0, abs=0.1)


@pytest.mark.parametrize("resname", ["POP", "DOP", "DLP", "DMP", "DPP"])
def test_default_selection_covers_all_patch_lipids(resname):
    u = _slab_universe()
    u.residues.resnames = [resname] * (len(u.residues) - 1) + ["ALA"]
    assert measure_membrane_geometry(u)["mthick_A"] == pytest.approx(36.0, abs=0.1)

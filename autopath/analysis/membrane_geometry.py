"""Membrane geometry for AMBER implicit-membrane PB (``mctrdz``, ``mthick``)."""
import numpy as np


LIPID_RESNAMES = "POP DOP DLP DMP DPP"  # residue names of the OpenMM lipid patches
DEFAULT_LIPID_SELECTION = f"resname {LIPID_RESNAMES} and name P"


def measure_membrane_geometry(universe, lipid_selection=DEFAULT_LIPID_SELECTION,
                              receptor_selection=None, frames=None,
                              thickness_range=(20.0, 60.0)):
    """Measure the membrane centre and thickness along z.

    ``mctrdz`` is the mean z of the selection, ``c``. ``mthick`` is
    ``mean(z > c) - mean(z < c)``.

    ``mctrdz`` depends on the frame of the trajectory given to ``MMPBSA.py``.
    It must be measured in that same frame: pass ``receptor_selection`` if the
    trajectory is centred on the receptor, omit it if it is in the box frame.
    A mismatch gives no error and no warning: ``MMPBSA.py`` returns plausible
    energies computed with the membrane in the wrong place.

    The frame ``MMPBSA.py`` scores is not necessarily the one measured here.
    With a solvated topology it autoimages the trajectory before stripping,
    and no RMS fit follows when ``memopt`` is set, so neither the box-frame
    value nor the lipid-minus-receptor value is established as the one it
    needs. Do not report membrane MM-PBSA energies until that frame has been
    checked against a run that keeps its intermediate files.

    Parameters
    ----------
    universe : MDAnalysis.Universe
        System with trajectory.
    lipid_selection : str
        Reference atoms of the membrane, by default the lipid phosphorus.
    receptor_selection : str, optional
        If given, ``mctrdz`` is the lipid centre minus the geometric centre of
        this selection (receptor-centred frame). Otherwise it is the absolute z.
    frames : slice, optional
        Frames to average over; all by default.
    thickness_range : tuple of float
        Accepted ``(min, max)`` per-frame thickness in Angstrom. A bilayer
        wrapped across the box boundary or a single-leaflet selection falls
        outside it and raises.

    Returns
    -------
    dict
        ``mctrdz_A``, ``mthick_A`` (Angstrom) and ``n_frames``.

    Raises
    ------
    ValueError
        If a selection or the frame slice matches nothing, a leaflet is empty,
        or a frame's thickness is outside ``thickness_range``.
    """
    lipid = universe.select_atoms(lipid_selection)
    if len(lipid) == 0:
        raise ValueError(f"lipid selection {lipid_selection!r} matched no atoms")
    receptor = None
    if receptor_selection is not None:
        receptor = universe.select_atoms(receptor_selection)
        if len(receptor) == 0:
            raise ValueError(f"receptor selection {receptor_selection!r} matched no atoms")

    # mean z shifts under unequal leaflet counts; whole-residue selections put leaflet means mid-leaflet
    centres, thicknesses = [], []
    for _ in universe.trajectory[frames if frames is not None else slice(None)]:
        z = lipid.positions[:, 2]
        c = z.mean()
        upper, lower = z[z > c], z[z < c]
        if len(upper) == 0 or len(lower) == 0:   # NaN thickness would slip past SET_ME
            raise ValueError(f"lipid selection {lipid_selection!r} has an empty leaflet")
        thick = upper.mean() - lower.mean()
        if not thickness_range[0] < thick < thickness_range[1]:
            raise ValueError(
                f"implausible membrane thickness {thick:.1f} A (accepted "
                f"{thickness_range}): wrapped bilayer or single-leaflet selection?")
        thicknesses.append(thick)
        centre = c
        if receptor is not None:
            centre -= receptor.center_of_geometry()[2]
        centres.append(centre)
    if not centres:
        raise ValueError(f"frames {frames!r} selected no frames")
    return {"mctrdz_A": float(np.mean(centres)),
            "mthick_A": float(np.mean(thicknesses)),
            "n_frames": len(centres)}


def amber_frame_range(start, stop, step=1):
    """Convert a 0-based, end-exclusive slice to MMPBSA.py frame settings.

    Parameters
    ----------
    start, stop, step : int
        Python/MDAnalysis slice bounds; all required, ``step`` positive.

    Returns
    -------
    tuple of int
        ``(startframe, endframe, interval)``, 1-based and inclusive.

    Raises
    ------
    ValueError
        If ``start`` is negative, ``stop`` is not above ``start``, or
        ``step`` is not positive.
    """
    if start < 0 or stop <= start or step < 1:
        raise ValueError(f"invalid slice ({start}, {stop}, {step}): need "
                         "0 <= start < stop and step >= 1")
    return start + 1, stop, step

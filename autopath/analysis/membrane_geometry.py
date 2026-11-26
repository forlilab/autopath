"""Membrane geometry for AMBER implicit-membrane PB (``mctrdz``, ``mthick``)."""
import numpy as np


def measure_membrane_geometry(universe, lipid_selection="resname POP and name P",
                              receptor_selection=None, frames=None):
    """Measure the membrane centre and thickness along z.

    ``mctrdz`` is the mean z of the selection, ``c``. ``mthick`` is
    ``mean(z > c) - mean(z < c)``.

    ``mctrdz`` depends on the frame of the trajectory given to ``MMPBSA.py``.
    It must be measured in that same frame: pass ``receptor_selection`` if the
    trajectory is centred on the receptor, omit it if it is in the box frame.
    A mismatch gives no error and no warning.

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

    Returns
    -------
    dict
        ``mctrdz_A``, ``mthick_A`` (Angstrom) and ``n_frames``.

    Raises
    ------
    ValueError
        If a selection or the frame slice matches nothing, or a leaflet is empty.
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
        thicknesses.append(upper.mean() - lower.mean())
        centre = c
        if receptor is not None:
            centre -= receptor.center_of_geometry()[2]
        centres.append(centre)
    if not centres:
        raise ValueError(f"frames {frames!r} selected no frames")
    return {"mctrdz_A": float(np.mean(centres)),
            "mthick_A": float(np.mean(thicknesses)),
            "n_frames": len(centres)}

import glob
import os
import logging
import shutil
import subprocess
import tempfile
import warnings
import requests
from pathlib import Path
from typing import Tuple, Optional, List

logger = logging.getLogger(__name__)

import numpy as np
import MDAnalysis as mda
import openmm.app as app
from openmm.app import Modeller
import openmm.unit as openmmunit
from pdbfixer.pdbfixer import PDBFixer

from pymol import cmd

from rdkit import Chem
from rdkit.Chem import AllChem

#TODO Add there the function to crop and cap a binding site from a PDB file, 
# given a ligand or x,y,z coords and a radius. Capping can use the chain vector to place ACE/NME caps, or use the PDBPreprocessor's _apply_caps method.

class PDBPreprocessor:
    """Prepare a PDB for MD simulation using PDBFixer and MDAnalysis.

    Wraps PDBFixer to fix missing atoms/residues, replace non-standard residues,
    add hydrogens at a target pH, and optionally cap chain termini with ACE/NME
    capping groups.

    Parameters
    ----------
    pdbfile : str or file-like, optional
        Path to the input PDB file, or an already-open file object / StringIO.
    pdbxfile : str or file-like, optional
        Same for PDBx/mmCIF input. Mutually exclusive with *pdbfile*.
    """

    def __init__(self, pdbfile=None, pdbxfile=None):
        if (pdbfile is None) == (pdbxfile is None):
            raise ValueError("supply exactly one of pdbfile or pdbxfile")
        # PDBFixer takes a path positionally but needs a FILE OBJECT for its pdbfile/pdbxfile
        # keywords, so route by input type. str() on a StringIO would yield a repr, not content.
        if pdbxfile is not None:
            src = pdbxfile if hasattr(pdbxfile, "read") else open(pdbxfile)
            self.fixer = PDBFixer(pdbxfile=src)
        elif hasattr(pdbfile, "read"):
            self.fixer = PDBFixer(pdbfile=pdbfile)
        else:
            self.fixer = PDBFixer(str(pdbfile))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fix(
        self,
        replace_nonstandard_residues: bool = True,
        keep_heterogens: bool = False,
        ignore_terminal_missing_residues: bool = False,
        pH: float = 7.4,
        discard_input_hydrogens: bool = False,
        cap_termini: bool = False,
    ) -> PDBFixer:
        """Fix common PDB problems and optionally cap chain termini.

        Parameters
        ----------
        replace_nonstandard_residues : bool
            Replace non-standard residues with their standard equivalents.
        keep_heterogens : bool
            If False, remove all heterogens except water.
        ignore_terminal_missing_residues : bool
            If True, missing residues at the very beginning or end of a chain
            are not modelled in.
        pH : float
            pH used to determine protonation states when adding hydrogens.
        discard_input_hydrogens : bool
            Remove all hydrogens from the input before re-adding them at the
            requested pH. Useful when input protonation states are incorrect.
        cap_termini : bool
            Add ACE (N-terminus) and NME (C-terminus) capping groups to each
            chain. Chains that already carry ACE or NME are not double-capped.

        Returns
        -------
        PDBFixer
            The PDBFixer object with the fixed, protonated (and optionally
            capped) structure.
        """
        if discard_input_hydrogens:
            modeller = Modeller(self.fixer.topology, self.fixer.positions)
            h_atoms = [a for a in modeller.topology.atoms() if a.element.symbol == 'H']
            modeller.delete(h_atoms)
            self.fixer.topology = modeller.topology
            self.fixer.positions = modeller.positions

        self.fixer.findMissingResidues()

        if ignore_terminal_missing_residues:
            chains = list(self.fixer.topology.chains())
            for key in list(self.fixer.missingResidues.keys()):
                chain = chains[key[0]]
                if key[1] == 0 or key[1] == len(list(chain.residues())):
                    del self.fixer.missingResidues[key]

        if replace_nonstandard_residues:
            self.fixer.findNonstandardResidues()
            self.fixer.replaceNonstandardResidues()

        if not keep_heterogens:
            self.fixer.removeHeterogens(keepWater=True)

        self.fixer.findMissingAtoms()
        self.fixer.addMissingAtoms()

        if cap_termini:
            # Strip only terminal-specific H atoms (N-terminal NH3+ and HXT)
            # so that user-defined protonation states on other residues are kept.
            modeller_tmp = Modeller(self.fixer.topology, self.fixer.positions)
            terminal_h = []
            for chain in modeller_tmp.topology.chains():
                residues = list(chain.residues())
                if not residues:
                    continue
                for atom in residues[0].atoms():
                    if atom.element.symbol == 'H' and atom.name in (
                        'H1', 'H2', 'H3', 'HN1', 'HN2', 'HN3'
                    ):
                        terminal_h.append(atom)
                for atom in residues[-1].atoms():
                    if atom.element.symbol == 'H' and atom.name == 'HXT':
                        terminal_h.append(atom)
            if terminal_h:
                modeller_tmp.delete(terminal_h)

            with tempfile.NamedTemporaryFile(suffix='.pdb', delete=False) as tmp_in, \
                 tempfile.NamedTemporaryFile(suffix='.pdb', delete=False) as tmp_out:
                tmp_in_path = tmp_in.name
                tmp_out_path = tmp_out.name
            app.PDBFile.writeFile(
                modeller_tmp.topology, modeller_tmp.positions, tmp_in_path, keepIds=True
            )
            self._apply_caps(tmp_in_path, tmp_out_path)
            self.fixer = PDBFixer(tmp_out_path)
            os.unlink(tmp_in_path)
            os.unlink(tmp_out_path)

        self.fixer.addMissingHydrogens(pH)
        return self.fixer

    # ------------------------------------------------------------------
    # Cap placement helpers (static — no instance state needed)
    # ------------------------------------------------------------------

    @staticmethod
    def _place_atom(prev_pos, base_pos, bond, angle_deg, others, n_steps=72):
        """Position an atom bonded to base_pos, at `bond` A and `angle_deg` from prev_pos.

        The torsion about prev->base is unconstrained for a cap, so it is spent on clash
        avoidance: every rotamer is scored by its closest approach to `others` and the
        roomiest is taken.

        This replaces straight-line extrapolation along a backbone axis, which is what the
        earlier code did (a 180 deg bond angle). Whenever a terminus folded back against its
        own chain the cap was extruded into it: across 8 PDE6D crystal forms that put ACE/NME
        methyl carbons 1.57-2.17 A from unrelated residues in 6 of them, close enough that
        meeko refused the receptor and only energy minimisation pulled the MD systems apart
        again.
        """
        u = base_pos - prev_pos
        u = u / np.linalg.norm(u)
        ref = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        p1 = np.cross(u, ref)
        p1 /= np.linalg.norm(p1)
        p2 = np.cross(u, p1)
        th = np.radians(angle_deg)

        best, best_score = None, -np.inf
        for phi in np.linspace(0.0, 2.0 * np.pi, n_steps, endpoint=False):
            w = np.cos(phi) * p1 + np.sin(phi) * p2
            pos = base_pos + bond * (-np.cos(th) * u + np.sin(th) * w)
            score = (np.linalg.norm(others - pos, axis=1).min()
                     if others is not None and len(others) else np.inf)
            if score > best_score:
                best, best_score = pos, score
        return best

    # Atom names whose position relative to a cap is fixed by the cap's own bond geometry,
    # so they carry no information for the torsion scan. Everything else in the capped
    # residue does move relative to the cap and must stay in the clash set -- including
    # proline's CD, which is bonded to N and sits exactly where ACE wants to go.
    _ACE_FIXED_TO_C   = ("N", "CA", "H", "HN", "H1", "H2", "H3", "HN1", "HN2", "HN3")
    _ACE_FIXED_TO_O   = ("N", "H", "HN", "H1", "H2", "H3", "HN1", "HN2", "HN3")
    _NME_FIXED_TO_CH3 = ("C", "OXT")

    @staticmethod
    def _own_residue_others(end_residue, keep_out_of):
        """Positions of the capped residue's own atoms that the cap must still avoid."""
        mask = [i for i, n in enumerate(end_residue.names) if n not in keep_out_of]
        return end_residue.positions[mask] if mask else np.empty((0, 3))

    @staticmethod
    def _get_ace_pos(end_residue, others=None):
        """Return (C, CH3, O) positions for an ACE cap at the N-terminus.

        The carbonyl carbon sits at a real CA-N-C angle (121 deg), not collinear with CA-N,
        and its torsion is chosen to keep the cap out of the protein. O and CH3 then follow
        from sp2 geometry at that carbon, again with the remaining rotation spent on clearance.

        `others` excludes the capped residue (the caller cannot know which of its atoms are
        legitimately close), so the subset that the cap can still collide with is added back
        here. Rotating about CA-N leaves the cap's distance to N and CA fixed but not its
        distance to the other N substituent, so on an N-terminal proline the scan was blind
        to CD and put the carbonyl O 0.97 A inside the pyrrolidine ring.
        """
        ca_pos = end_residue.positions[np.where(end_residue.names == "CA")[0][0]]
        n_pos  = end_residue.positions[np.where(end_residue.names == "N" )[0][0]]

        base = others if others is not None else np.empty((0, 3))
        others_c = np.vstack([base, PDBPreprocessor._own_residue_others(
            end_residue, PDBPreprocessor._ACE_FIXED_TO_C)])
        others_o = np.vstack([base, PDBPreprocessor._own_residue_others(
            end_residue, PDBPreprocessor._ACE_FIXED_TO_O)])

        C1_pos = PDBPreprocessor._place_atom(ca_pos, n_pos, 1.36, 121.0, others_c)
        others = others_o

        # sp2 at C1: O and CH3 are coplanar with N, 120 deg apart on either side
        v_c1n = (n_pos - C1_pos) / np.linalg.norm(n_pos - C1_pos)
        ref = np.array([1.0, 0.0, 0.0]) if abs(v_c1n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        q1 = np.cross(v_c1n, ref)
        q1 /= np.linalg.norm(q1)
        q2 = np.cross(v_c1n, q1)

        best, best_score = None, -np.inf
        for phi in np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False):
            perp = np.cos(phi) * q1 + np.sin(phi) * q2
            o = C1_pos + 1.23 * (-0.5 * v_c1n + 0.866 * perp)
            ch3 = C1_pos + 1.52 * (-0.5 * v_c1n - 0.866 * perp)
            if others is not None and len(others):
                score = min(np.linalg.norm(others - o, axis=1).min(),
                            np.linalg.norm(others - ch3, axis=1).min())
            else:
                score = np.inf
            if score > best_score:
                best, best_score = (o, ch3), score
        O_pos, CH3_pos = best

        return C1_pos, CH3_pos, O_pos  # order matches ace_names = ["C", "CH3", "O"]

    @staticmethod
    def _get_nme_pos(end_residue, others=None):
        """Return (N, CH3) positions for an NME cap at the C-terminus.

        The amide N is fully determined by sp2 geometry at the terminal carbonyl carbon: it
        is the third substituent, anti to both O and CA. OXT is deliberately NOT used as a
        guide even when present.
        """
        c_pos  = end_residue.positions[np.where(end_residue.names == "C" )[0][0]]
        o_pos  = end_residue.positions[np.where(end_residue.names == "O" )[0][0]]
        ca_pos = end_residue.positions[np.where(end_residue.names == "CA")[0][0]]

        v_co  = (o_pos  - c_pos) / np.linalg.norm(o_pos  - c_pos)
        v_cca = (ca_pos - c_pos) / np.linalg.norm(ca_pos - c_pos)
        n_dir = -(v_co + v_cca)
        n_dir /= np.linalg.norm(n_dir)
        N_position = c_pos + 1.33 * n_dir            # amide C-N

        # As in _get_ace_pos, the capped residue's own atoms are added back to the clash
        # set: rotating the methyl about C-N keeps it equidistant from C but not from O,
        # CA or the side chain.
        base = others if others is not None else np.empty((0, 3))
        others = np.vstack([base, PDBPreprocessor._own_residue_others(
            end_residue, PDBPreprocessor._NME_FIXED_TO_CH3)])

        # methyl at a real 120 deg C-N-CH3 angle; torsion chosen for clearance
        C_position = PDBPreprocessor._place_atom(c_pos, N_position, 1.45, 120.0, others)
        return N_position, C_position

    @staticmethod
    def _create_cap_universe(n_atoms, name, resname, positions, resids, segid):
        u_new = mda.Universe.empty(
            n_atoms=n_atoms,
            n_residues=n_atoms,
            atom_resindex=np.arange(n_atoms),
            residue_segindex=np.arange(n_atoms),
            n_segments=n_atoms,
            trajectory=True,
        )
        u_new.add_TopologyAttr('name', name)
        u_new.add_TopologyAttr('resid', resids)
        u_new.add_TopologyAttr('resname', resname)
        u_new.atoms.positions = positions
        u_new.add_TopologyAttr('segid', n_atoms * [segid])
        u_new.add_TopologyAttr('chainID', n_atoms * [segid])
        return u_new

    # ------------------------------------------------------------------
    # Cap application
    # ------------------------------------------------------------------

    def _apply_caps(self, pdb_in: str, pdb_out: str) -> None:
        """Add ACE (N-terminus) and NME (C-terminus) capping groups.

        Skips termini that already carry ACE or NME/NMA — no double-capping.
        Non-protein atoms (waters, ions) are preserved unchanged.
        Expects terminal residues to be hydrogen-free (caller's responsibility).
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            u = mda.Universe(pdb_in)

        protein_sel     = u.select_atoms("protein")
        non_protein_sel = u.select_atoms("not protein")

        if len(protein_sel) == 0:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                u.atoms.write(pdb_out)
            return

        protein_u = mda.Merge(protein_sel)

        res_start = 0
        segment_universes = []

        for seg in protein_u.segments:
            segid    = seg.segid
            skip_ace = seg.residues[0].resname  in ("ACE",)
            skip_nme = seg.residues[-1].resname in ("NME", "NMA")

            if skip_ace and skip_nme:
                segment_universes.append(mda.Merge(seg.atoms))
                res_start = seg.residues.resids[-1]
                continue

            last_res = seg.residues[-1].atoms

            # Remove OXT before merging (NME takes its place)
            if not skip_nme and "OXT" in last_res.names:
                oxt_index = last_res.select_atoms("name OXT")[0].index
                Chain = seg.atoms.select_atoms(f"not index {oxt_index}")
            else:
                Chain = seg.atoms

            parts = []

            # everything the cap must not run into (its own residue excluded, since the cap
            # is bonded to it and is legitimately close)
            all_pos = protein_u.atoms.positions

            if not skip_ace:
                first_res    = seg.residues[0].atoms
                ace_positions = self._get_ace_pos(
                    first_res, np.delete(all_pos, first_res.indices, axis=0))
                ace_names    = ["C", "CH3", "O"]
                ace_universe = self._create_cap_universe(
                    n_atoms=len(ace_positions),
                    name=ace_names,
                    resname=len(ace_names) * ["ACE"],
                    positions=ace_positions,
                    resids=seg.residues[0].resid * np.ones(len(ace_names)),
                    segid=segid,
                )
                parts.append(ace_universe.atoms)

            parts.append(Chain)

            if not skip_nme:
                nme_positions = self._get_nme_pos(
                    last_res, np.delete(all_pos, last_res.indices, axis=0))
                # "C" for the methyl carbon is PDBFixer's own NME naming, and fix() re-runs
                # PDBFixer after capping, so any other name here is silently normalised back
                # to this one. Tools that expect the Amber name must
                # rename downstream -- it cannot be fixed from here.
                nme_names    = ["N", "C"]
                nme_universe = self._create_cap_universe(
                    n_atoms=len(nme_names),
                    name=nme_names,
                    resname=len(nme_names) * ["NME"],
                    positions=nme_positions,
                    resids=(seg.residues[-1].resid + 2) * np.ones(len(nme_names)),
                    segid=segid,
                )
                parts.append(nme_universe.atoms)

            u_all = mda.Merge(*parts)

            # Assign sequential residue IDs
            new_resids = []
            if not skip_ace:
                new_resids.extend([res_start + 1] * 3)
                chain_start = res_start + 2
            else:
                chain_start = res_start + 1
            chain_resids = list(np.arange(chain_start, Chain.residues.n_residues + chain_start))
            new_resids.extend(chain_resids)
            if not skip_nme:
                nme_id = chain_resids[-1] + 1
                new_resids.extend([nme_id, nme_id])

            u_all.atoms.residues.resids = np.array(new_resids)
            res_start = u_all.atoms.residues.resids[-1]
            segment_universes.append(u_all)

        parts_final = [seg.atoms for seg in segment_universes]
        if len(non_protein_sel) > 0:
            parts_final.append(non_protein_sel)
        all_uni = mda.Merge(*parts_final)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            all_uni.atoms.write(pdb_out)


# ---------------------------------------------------------------------------
# Standalone PDB / structure utilities
# ---------------------------------------------------------------------------

def fetch_smiles(ligand_name: str) -> str:
    """Fetch the SMILES string for a ligand from the PDB Chemical Component Dictionary.

    Parameters
    ----------
    ligand_name : str
        Three-letter CCD code (e.g. ``"ATP"``).

    Returns
    -------
    str
        Canonical SMILES string.

    Raises
    ------
    requests.HTTPError
        If the CCD REST API returns a non-200 status.
    """
    url = f"https://data.rcsb.org/rest/v1/core/chemcomp/{ligand_name}"
    response = requests.get(url)
    if response.status_code != 200:
        response.raise_for_status()
    data = response.json()
    desc = data.get("rcsb_chem_comp_descriptor", {})
    # RCSB returns SMILES / SMILES_stereo (upper case).
    # SMILES_stereo is preferred: it carries the stereochemistry.
    smiles = None
    for key in ("SMILES_stereo", "SMILES", "smiles_stereo", "smiles"):
        if desc.get(key):
            smiles = desc[key]
            break
    if not smiles:
        raise KeyError(
            f"no SMILES for {ligand_name} in rcsb_chem_comp_descriptor "
            f"(keys: {sorted(desc)})")
    logger.debug(f"SMILES for {ligand_name}: {smiles}")
    return smiles


def get_scrubbed_smile(ligand_name: str) -> str:
    """Fetch a CCD SMILES and return the FIRST protonation/tautomer state at pH 7.4.

    Uses ``molscrub.Scrub``. Be careful cuause this will just give you the first protonmer/tautomer
    No guarantee that this is the most relevant one for your system.

    Parameters
    ----------
    ligand_name : str
        Three-letter CCD code (e.g. ``"ATP"``).

    Returns
    -------
    str
        Canonical SMILES of the dominant protonation state at pH 7.4.
    """
    # Imported here rather than at module scope: molscrub is only needed by this one function,
    # and a top-level import made PDBPreprocessor unimportable in other places.
    # #TODO consider chainging this
    from molscrub import Scrub

    smiles = fetch_smiles(ligand_name)
    scrub = Scrub(ph_low=7.4, ph_high=7.4)
    scrubbed_mol = scrub(Chem.MolFromSmiles(smiles))[0]
    scrubbed_smiles = Chem.MolToSmiles(scrubbed_mol)

    return scrubbed_smiles


def fetch_pdb(pdb_id: str, pdb_chain_ids: str, save_dir: str) -> str:
    """Retrieve a PDB structure from the RCSB and save it locally via PyMOL.

    Parameters
    ----------
    pdb_id : str
        PDB accession code, optionally with a chain suffix (e.g. ``"1xyz_A"``).
        When a chain suffix is present only that chain is saved.
    pdb_chain_ids : str
        Dash-separated chain IDs to extract when no chain suffix is in ``pdb_id``
        (e.g. ``"A-B"``). Pass ``None`` to save all chains.
    save_dir : str
        Directory where the PDB file is written.

    Returns
    -------
    str
        Absolute path to the saved PDB file.
    """
    os.makedirs(save_dir, exist_ok=True)
    pdb_save_path = f"{save_dir}/{pdb_id}.pdb"

    cmd.reinitialize()
    if len(pdb_id.split('_')) > 1:
        pdb_id_wo_chain = pdb_id.split('_')[0]
        chain_id = pdb_id.split('_')[1]
        cmd.fetch(pdb_id_wo_chain, async_=0)
        cmd.save(pdb_save_path, f"chain {chain_id} and {pdb_id_wo_chain}")
    else:
        cmd.fetch(pdb_id, async_=0)
        if pdb_chain_ids is not None:
            pdb_chain_ids = pdb_chain_ids.replace('-','+')
            cmd.save(pdb_save_path, f"chain {pdb_chain_ids} and {pdb_id}")
        else:
            cmd.save(pdb_save_path, pdb_id)
    cmd.delete('all')

    if len(pdb_id.split('_')) > 1:
        fetch_pdb_id = pdb_id_wo_chain.lower()
    else:
        fetch_pdb_id = pdb_id.lower()

    fetch_path = f"./{fetch_pdb_id}.cif"
    if os.path.exists(fetch_path):
        os.remove(fetch_path)

    return pdb_save_path


def get_ligand_name(pdb_path: str) -> str | None:
    """Return the three-letter residue name of the single organic ligand in a PDB complex.

    Parameters
    ----------
    pdb_path : str
        Path to the PDB file.

    Returns
    -------
    str or None
        Residue name of the ligand, or ``None`` if no organic molecules are found.

    Raises
    ------
    RuntimeError
        If more than one distinct organic ligand is present (ambiguous selection).
    """
    cmd.reinitialize()
    cmd.load(pdb_path, "receptor_w_ligand")
    cmd.select("org", "organic")
    model = cmd.get_model("org")
    ligand_names = list(set(atom.resn for atom in model.atom))
    logger.debug(f"Ligands present in {pdb_path}: {ligand_names}")

    if len(ligand_names) > 1:
        raise RuntimeError(
            f"Tried to automatically determine the ligand name in {pdb_path}, "
            f"but more than one organic molecule is present: {ligand_names}."
        )
    elif len(ligand_names) == 1:
        return ligand_names[0]
    else:
        return None


def save_receptor_and_ligand_from_pdb(
    pdb_path: str,
    pdb_id: str,
    save_dir: str,
    inorg_cofactor_name: str = None,
    inorg_cofactor_resid: str = None,
    org_colig_name: str = None,
    org_colig_resid: str = None,
    ignore_colig_simulation: bool = False,
    ligand_name: str = None,
    ligand_resid: str = None,
    use_ccd_smiles_for_lig: bool = False,
    use_ccd_smiles_for_colig: bool = False,
    include_waters: bool = True,
    water_resids: List[str] = None,
    water_chainids: List[str] = None,
)  -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str], Optional[str]]:
    """Extract and save receptor, organic co-ligand, and primary ligand from a raw PDB file.

    Parameters
    ----------
    pdb_path : str
        Path to the raw PDB file.
    pdb_id : str
        PDB accession code (used as a filename stem for output files).
    save_dir : str
        Directory where output files are written.
    inorg_cofactor_name : str or None
        Three-letter residue name of an inorganic cofactor (metal ion, etc.) to
        include in the receptor file.
    inorg_cofactor_resid : str or None
        Residue ID (optionally with chain, e.g. ``"101_A"``) for the inorganic
        cofactor. Required when multiple copies are present.
    org_colig_name : str or None
        Three-letter residue name of an organic co-ligand to save separately.
    org_colig_resid : str or None
        Residue ID (optionally with chain) for the organic co-ligand.
    ignore_colig_simulation : bool
        If True, treat the organic co-ligand as part of the receptor rather than
        as a separate entity (reserved for future use).
    ligand_name : str or None
        Three-letter residue name of the primary ligand to extract. If None,
        only the receptor is saved.
    ligand_resid : str or None
        Residue ID (optionally with chain, e.g. ``"200_B"``) for the primary
        ligand. Required when multiple copies are present.
    use_ccd_smiles_for_lig : bool
        If True, fetch the raw CCD SMILES for the ligand; otherwise use the
        pH 7.4 tautomer from :func:`get_scrubbed_smile`.
    use_ccd_smiles_for_colig : bool
        Same as above for the organic co-ligand.
    include_waters : bool
        If True, retain crystallographic water molecules in the receptor.
    water_resids : list of str or None
        Residue IDs of specific waters to retain (all others excluded).
    water_chainids : list of str or None
        Chain IDs for filtering retained waters.

    Returns
    -------
    tuple of (str or None, str or None, str or None, str or None, str or None)
        ``(rec_path, lig_path, lig_smiles, org_colig_path, org_colig_smiles)``
        Any element is ``None`` if the corresponding entity was not requested or
        not found.

    Raises
    ------
    RuntimeError
        If the requested ligand is not found in the PDB file.
    """
    cmd.reinitialize()
    cmd.load(pdb_path, "complex")

    keep_criteria = ["polymer"]

    if include_waters:
        if water_resids is None:
            keep_criteria.append("resn HOH")
        elif water_resids is not None and water_chainids is not None:
            water_resids = "+".join(water_resids)
            water_chainids = "+".join(water_chainids)
            keep_criteria.append(f"resn HOH and resid {water_resids} and chain {water_chainids}")
        elif water_resids is not None:
            water_resids = "+".join(water_resids)
            keep_criteria.append(f"resn HOH and resid {water_resids}")
        elif water_chainids is not None:
            water_chainids = "+".join(water_chainids)
            keep_criteria.append(f"resn HOH and chain {water_chainids}")

    if inorg_cofactor_name:
        sel = f"resn {inorg_cofactor_name}"
        if inorg_cofactor_resid:
            if len(inorg_cofactor_resid.split('_')) == 2:
                iocl_resid, iocl_chainid = inorg_cofactor_resid.split('_')
                sel += f" and resid {iocl_resid} and chain {iocl_chainid}"
            else:
                sel += f" and resid {inorg_cofactor_resid}"
        keep_criteria.append(sel)

    if org_colig_name:
        sel = f"resn {org_colig_name}"
        if org_colig_resid:
            if len(org_colig_resid.split('_')) == 2:
                ocl_resid, ocl_chainid = org_colig_resid.split('_')
                sel += f" and resid {ocl_resid} and chain {ocl_chainid}"
            else:
                sel += f" and resid {org_colig_resid}"
        cmd.create("org_colig_obj", sel)
        org_colig_path = f"{save_dir}/{pdb_id}_org_colig.sdf"
        cmd.save(org_colig_path, "org_colig_obj")
        if use_ccd_smiles_for_colig:
            org_colig_smiles = fetch_smiles(org_colig_name)
        else:
            org_colig_smiles = get_scrubbed_smile(org_colig_name)
        Path(f"{save_dir}/{pdb_id}_org_colig_smiles.txt").write_text(org_colig_smiles)
    else:
        org_colig_path = None
        org_colig_smiles = None

    selection_string = " or ".join(keep_criteria)
    cmd.create("receptor_obj", f"{selection_string}")

    rec_path = f"{save_dir}/{pdb_id}_receptor.pdb"
    cmd.save(rec_path, "receptor_obj")
    logger.info(f"Saved receptor (without ligand) to {rec_path}")

    if ligand_name is None:
        return rec_path, None, None, None, None

    cmd.reinitialize()
    cmd.load(pdb_path)

    # Try to extract conformer A first (in case multiple alternate conformers exist)
    if ligand_resid is None:
        cmd.select("ligand", f"resn {ligand_name} and alt A")
    else:
        if len(ligand_resid.split('_')) == 2:
            l_resid, l_chainid = ligand_resid.split('_')
            cmd.select("ligand", f"resn {ligand_name} and resid {l_resid} and chain {l_chainid} and alt A")
        else:
            cmd.select("ligand", f"resn {ligand_name} and resid {ligand_resid} and alt A")
    objects = cmd.get_object_list("ligand")

    if len(objects) > 0:
        logger.info(f"Multiple conformers found for ligand {ligand_name}; extracting conformer A.")
        cmd.extract("ligand_obj", "ligand")
        lig_path = f"{save_dir}/{pdb_id}_ligand.sdf"
        cmd.save(lig_path, "ligand_obj")
        logger.info(f"Saved ligand (conformer A) to {lig_path}")
    else:
        if ligand_resid is None:
            cmd.select("ligand", f"resn {ligand_name}")
        else:
            if len(ligand_resid.split('_')) == 2:
                l_resid, l_chainid = ligand_resid.split('_')
                cmd.select("ligand", f"resn {ligand_name} and resid {l_resid} and chain {l_chainid}")
            else:
                cmd.select("ligand", f"resn {ligand_name} and resid {ligand_resid}")
        objects = cmd.get_object_list("ligand")
        if len(objects) > 0:
            cmd.extract("ligand_obj", "ligand")
            lig_path = f"{save_dir}/{pdb_id}_ligand.sdf"
            cmd.save(lig_path, "ligand_obj")
            logger.info(f"Saved ligand to {lig_path}")
        else:
            raise RuntimeError(
                f"No ligand with name '{ligand_name}' found in {pdb_path}."
            )

    if use_ccd_smiles_for_lig:
        lig_smiles = fetch_smiles(ligand_name)
    else:
        lig_smiles = get_scrubbed_smile(ligand_name)
    Path(f"{save_dir}/{pdb_id}_ligand_smiles.txt").write_text(lig_smiles)

    return rec_path, lig_path, lig_smiles, org_colig_path, org_colig_smiles


def save_receptor_and_ligand_from_openmm(
    pdb_path: str,
    save_dir: str,
    inorg_cofactor_name: str = None,
    org_colig_name: str = None,
    remove_H_colig: bool = True,
    ligand_name: str = None,
    water_resids: List[str] = None,
    water_chainids: List[str] = None,
    output_fname_rec: str = None,
    output_fname_lig: str = None,
)  -> None:
    """Extract and save receptor and ligand files from an OpenMM-generated PDB.

    Parameters
    ----------
    pdb_path : str
        Path to the OpenMM output PDB (may contain solvent, ions, etc.).
    save_dir : str
        Directory where output files are written.
    inorg_cofactor_name : str or None
        Three-letter residue name of an inorganic cofactor to include in the receptor.
    org_colig_name : str or None
        Three-letter residue name of an organic co-ligand to include in the receptor.
    remove_H_colig : bool
        If True, remove hydrogens from the organic co-ligand before saving. Set to
        True by default to facilitate Meeko's parameterization of unknown residues.
    ligand_name : str or None
        Three-letter residue name of the primary ligand to extract separately. If
        None, only the receptor file is written.
    water_resids : list of str or None
        Residue IDs of crystallographic waters to retain in the receptor.
    water_chainids : list of str or None
        Chain IDs for filtering retained waters.
    output_fname_rec : str or None
        Output filename for the receptor PDB (extension must be included). Defaults
        to ``{stem}_receptor.pdb``.
    output_fname_lig : str or None
        Output filename for the ligand PDB (extension must be included). Defaults
        to ``{stem}_ligand.pdb``.
    """
    fname = os.path.splitext(os.path.basename(pdb_path))[0]
    if output_fname_rec is None:
        rec_path = f"{save_dir}/{fname}_receptor.pdb"
    if output_fname_lig is None:
        lig_path = f"{save_dir}/{fname}_ligand.pdb"
    if output_fname_rec is not None:
        rec_path = f"{save_dir}/{output_fname_rec}"
    if output_fname_lig is not None:
        lig_path = f"{save_dir}/{output_fname_lig}"

    cmd.reinitialize()
    cmd.load(pdb_path, "complex")

    keep_criteria = ["polymer"]

    if water_resids is not None and water_chainids is not None:
        water_resids = "+".join(water_resids)
        water_chainids = "+".join(water_chainids)
        keep_criteria.append(f"resn HOH and resid {water_resids} and chain {water_chainids}")
    elif water_resids is not None:
        water_resids = "+".join(water_resids)
        keep_criteria.append(f"resn HOH and resid {water_resids}")
    elif water_chainids is not None:
        water_chainids = "+".join(water_chainids)
        keep_criteria.append(f"resn HOH and chain {water_chainids}")

    if inorg_cofactor_name:
        sel = f"resn {inorg_cofactor_name}"
        keep_criteria.append(sel)

    if org_colig_name:
        if remove_H_colig:
            sel = f"resn {org_colig_name} and not elem H"
        else:
            sel = f"resn {org_colig_name}"
        keep_criteria.append(sel)

    selection_string = " or ".join(keep_criteria)
    cmd.create("receptor_obj", f"{selection_string}")

    cmd.save(rec_path, "receptor_obj")
    logger.info(f"Saved receptor (without ligand) to {rec_path}")

    if ligand_name:
        cmd.create("ligand_obj", f"resn {ligand_name}")
        cmd.save(lig_path, "ligand_obj")
        logger.info(f"Saved ligand to {lig_path}")

    return


def assign_bondOrders(mol: Chem.Mol = None, template_smiles: str = None):
    """Assign bond orders from a SMILES template to a molecule (e.g. from a PDB).

    PDB files do not encode bond orders, so this function is used to correct a
    molecule loaded from PDB coordinates by matching it against a SMILES template.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Target molecule whose bond orders will be corrected (e.g. loaded from PDB).
    template_smiles : str
        SMILES string of the reference molecule with correct bond orders.

    Returns
    -------
    rdkit.Chem.Mol
        Molecule with corrected bond orders and explicit hydrogens added, or the
        original ``mol`` if template generation or matching fails.
    """
    try:
        template_mol = Chem.MolFromSmiles(template_smiles)
    except Exception:
        logger.error(f"Could not generate template molecule from {template_smiles}")
        return mol

    # Assign bond orders from the template to the target molecule
    new_mol = AllChem.AssignBondOrdersFromTemplate(template_mol, mol)
    new_mol = Chem.AddHs(new_mol, addCoords=True)

    if new_mol is None:
        logger.error(f"Could not assign bond orders from template {template_smiles}")
        return mol

    return new_mol


def align_structures_on_site(
    structures: List[str],
    site_resid: int,
    site_chain: str = None,
    site_resname: str = None,
    site_anchor_xyz: dict = None,
    radius: float = 14.0,
    reference: str = None,
    out_dir: str = None,
    suffix: str = "_aligned",
    require_same_resname: bool = True,
) -> List[dict]:
    """Superpose several structures of the same protein onto a common *site* frame.

    ``align_trajectory_pytraj`` and ``wrap_align_save_traj`` align frames of one trajectory;
    this handles the other case -- a set of separate crystal forms of the same protein that
    must share one coordinate frame so that a single docking box, and a pose docked into any
    of them, is transferable across the whole ensemble.
    Matching purely on residue number silently superposes non-identical sequences

    Parameters
    ----------
    structures : list of str
        Paths to the PDB files to align. All must contain the site residue.
    site_resid : int
        Residue number of the site (author/PDB numbering).
    site_chain : str, optional
        Preferred chain of the site residue. Treated as a HINT, not a requirement: PDBFixer
        and OpenMM relabel chains on write (a site on chain ``B``, or on a multi-character
        mmCIF chain such as ``BBB``, comes back as ``A``), so insisting on the original label
        makes the lookup fail on structures that are otherwise fine. If the hint does not
        match, any chain carrying the residue is used and a warning is logged.
    site_resname : str, optional
        Expected residue name (e.g. ``"THR"``). Used to disambiguate when the chain hint fails
        and several chains contain the residue number -- and to catch the case where the
        numbering does not mean what the caller thinks it does.
    site_anchor_xyz : dict, optional
        ``{structure_path: (x, y, z)}`` giving the approximate site CA position in each
        structure's own frame; the nearest CA is used as the anchor. This is the ROBUST way to
        identify the site, because neither chain labels nor residue numbers reliably survive
        preparation. Chains are relabelled on write (a site on chain ``B``, or on a
        multi-character mmCIF chain ``BBB``, returns as ``A``), and residue numbers above 9999
        overflow the 4-character PDB column -- MAPK14 5WJJ comes back numbered 9996-10360, so
        its V102 is parsed as resid 10102. Coordinates survive both, since fixing only adds
        atoms. Falls back to the resid/resname lookup when not supplied.
    radius : float
        Residues with a CA within this distance of the site residue's CA define the fit.
        The default of 14 A matches the reach of a typical small-molecule probe.
    reference : str, optional
        Structure to align onto. Defaults to the first entry of ``structures``.
    out_dir : str, optional
        Where to write the aligned copies. Defaults to alongside each input.
    suffix : str
        Appended to the output stem.
    require_same_resname : bool
        Only use positions where both structures agree on the residue name.

    Returns
    -------
    list of dict
        One record per structure: ``path``, ``n_fit_atoms``, ``n_resname_mismatch``,
        ``rmsd`` (site RMSD to the reference, A) and ``is_reference``.
    """
    from MDAnalysis.analysis import align as mda_align

    def _same_segment(near, anchor):
        """Keep only fit residues from the anchor's OWN chain.

        The fit must not include partner chains.
        Apo entries have no partner, so complexed and apo structures would be
        fitted on different atom sets and their RMSDs would not be comparable. Matching on
        segindex rather than segid because ids are not unique after preparation.
        """
        try:
            return near[near.segindices == anchor.segindices[0]]
        except Exception:
            return near

    if not structures:
        return []
    reference = reference or structures[0]

    def site_map(u, path=None):
        """{resid offset: (CA position, resname)} for residues near the site."""
        # geometric anchor first: immune to chain relabelling and resid overflow
        if site_anchor_xyz and path and path in site_anchor_xyz:
            cas = u.select_atoms("name CA")
            if len(cas):
                ref_xyz = np.asarray(site_anchor_xyz[path], dtype=float)
                d = np.linalg.norm(cas.positions - ref_xyz, axis=1)
                j = int(np.argmin(d))
                if d[j] <= 2.0:                     # same atom, allowing for added atoms
                    anchor = cas[j:j + 1]
                    near = u.select_atoms(
                        f"name CA and point {anchor.positions[0][0]} "
                        f"{anchor.positions[0][1]} {anchor.positions[0][2]} {radius}")
                    near = _same_segment(near, anchor)
                    off = anchor.resids[0]
                    return {a.resid - off: (a.position, a.resname) for a in near}, anchor
                logger.warning("nearest CA is %.1f A from the supplied anchor in %s", d[j], path)
        base = f"resid {site_resid} and name CA"
        if site_resname:
            base += f" and resname {site_resname}"
        anchor = None
        for sel in ([f"{base} and segid {site_chain}",
                     f"{base} and chainID {site_chain}"] if site_chain else []):
            try:
                hit = u.select_atoms(sel)
            except Exception:
                continue
            if len(hit):
                anchor = hit
                break
        if anchor is None or len(anchor) == 0:
            # chain hint failed -- PDBFixer/OpenMM relabel chains, so fall back to any chain
            anchor = u.select_atoms(base)
            if len(anchor) > 1 and site_chain:
                logger.warning(
                    "chain %s not found for resid %s; using chain %s instead",
                    site_chain, site_resid, anchor.chainIDs[0]
                    if hasattr(anchor, "chainIDs") else "?")
            if len(anchor) > 1:
                anchor = anchor[:1]                # first copy; NCS mates are equivalent
        if len(anchor) == 0:
            return None, None
        near = u.select_atoms(
            f"name CA and point {anchor.positions[0][0]} {anchor.positions[0][1]} "
            f"{anchor.positions[0][2]} {radius}")
        near = _same_segment(near, anchor)      # partner chains must not enter the fit
        return {a.resid - site_resid: (a.position, a.resname) for a in near}, anchor

    ref_u = mda.Universe(reference)
    ref_map, ref_anchor = site_map(ref_u, reference)
    if ref_map is None:
        raise ValueError(f"site residue {site_resid} not found in reference {reference}")

    out = []
    for path in structures:
        is_ref = os.path.abspath(path) == os.path.abspath(reference)
        u = mda.Universe(path)
        here, _ = site_map(u, path)
        if here is None:
            logger.warning("site residue %s not found in %s, skipped", site_resid, path)
            continue

        shared = [k for k in here if k in ref_map]
        if require_same_resname:
            good = [k for k in shared if here[k][1] == ref_map[k][1]]
        else:
            good = shared
        n_mismatch = len(shared) - len(good)
        if len(good) < 3:
            logger.warning("%s: only %d identity-matched site residues, skipped",
                           path, len(good))
            continue

        rmsd = 0.0
        if not is_ref:
            mob = np.array([here[k][0] for k in good], dtype=np.float64)
            ref = np.array([ref_map[k][0] for k in good], dtype=np.float64)
            mob_c, ref_c = mob.mean(axis=0), ref.mean(axis=0)
            R, rmsd = mda_align.rotation_matrix(mob - mob_c, ref - ref_c)
            # applied to EVERY atom, not just the fitted subset
            u.atoms.translate(-mob_c)
            u.atoms.rotate(R)
            u.atoms.translate(ref_c)

        stem = Path(path).stem + suffix + ".pdb"
        dest = str(Path(out_dir) / stem) if out_dir else str(Path(path).with_name(stem))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        u.atoms.write(dest)
        out.append(dict(path=dest, source=path, n_fit_atoms=len(good),
                        n_resname_mismatch=n_mismatch, rmsd=float(rmsd),
                        is_reference=is_ref))
        logger.info("%s: fitted on %d site residues (%d rejected), site RMSD %.2f A",
                    Path(path).name, len(good), n_mismatch, rmsd)
    return out


def normalize_ids_for_pdb(topology, warn: bool = True) -> dict:
    """Make chain and residue identifiers survive a round trip through PDB format.

    Two identifiers are silently corrupted when an OpenMM topology is written to PDB, and
    both break any later ``resid X and segid Y`` lookup against the written file:

    **Residue numbers outside 1-9999.** ``PDBPreprocessor.fix`` defaults to
    ``ignore_terminal_missing_residues=False``, so PDBFixer models in unresolved terminal
    residues -- typically an expression tag. Those are numbered downwards from the first
    observed residue and go non-positive, and the PDB writer emits them modulo 10000.

    **Multi-character chain ids.** mmCIF allows them (7Q9Q uses ``BBB``); PDB has one column,
    so they are truncated or replaced, and distinct chains can collide onto one letter.

    This renumbers offending residues into a safe range and remaps chains to unique single
    characters, returning the mapping so the original identity is recoverable rather than
    lost. Call it before writing; the topology is modified in place.

    Returns
    -------
    dict
        ``{"residues": {(new_chain, new_resid): (old_chain, old_resid)}, "chains":
        {new: old}, "n_renumbered": int, "n_rechained": int}``
    """
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    chain_map, res_map = {}, {}
    used = set()
    n_renum = n_rechain = 0

    for i, chain in enumerate(topology.chains()):
        old_cid = chain.id
        cid = old_cid if (len(str(old_cid)) == 1 and str(old_cid) not in used) else None
        if cid is None:
            cid = next((c for c in alphabet if c not in used), "X")
            n_rechain += 1
        used.add(cid)
        chain.id = cid
        chain_map[cid] = old_cid

        # find the smallest id so the whole chain can be shifted rather than renumbered
        ids = []
        for res in chain.residues():
            try:
                ids.append(int(res.id))
            except (TypeError, ValueError):
                ids.append(None)
        numeric = [v for v in ids if v is not None]
        # Undo the modulo-10000 wrap first. PDBFixer numbers modelled terminal residues
        # downwards from the first observed one, so an expression tag becomes -4..0 and is
        # stored as 9996..9999 -- which sits BEFORE residue 1 in the chain and is therefore
        # non-monotonic rather than out of range, so a plain min/max check misses it.
        if len(numeric) > 1:
            tail = [v for v in numeric[1:] if v < 1000]
            if tail and numeric[0] >= 9000 and numeric[0] > max(tail):
                for k, v in enumerate(ids):
                    if v is not None and v >= 9000:
                        ids[k] = v - 10000
                numeric = [v for v in ids if v is not None]
        shift = 0
        if numeric and (min(numeric) < 1 or max(numeric) > 9999):
            # keep the spacing (and therefore any author gaps) but move into range
            shift = 1 - min(numeric) if min(numeric) < 1 else 0
            if max(numeric) + shift > 9999:
                shift = 1 - min(numeric)          # last resort: start the chain at 1
        for res, old in zip(chain.residues(), ids):
            if old is None:
                continue
            new = old + shift
            if new != old:
                n_renum += 1
            res.id = str(new)
            res_map[(cid, new)] = (old_cid, old)

    if warn and (n_renum or n_rechain):
        logger.warning(
            "normalize_ids_for_pdb: renumbered %d residues and relabelled %d chains so they "
            "survive PDB format; use the returned map to recover original identifiers",
            n_renum, n_rechain)
    return {"residues": res_map, "chains": chain_map,
            "n_renumbered": n_renum, "n_rechained": n_rechain}


# --------------------------------------------------------------------------
# Membrane orientation
# --------------------------------------------------------------------------

_AMINO = frozenset(
    "ALA ARG ASN ASP CYS CYX GLN GLU GLY HIS HID HIE HIP ILE LEU LYS LYN MET PHE "
    "PRO SER THR TRP TYR VAL ASH GLH CYM HYP ACE NME NMA".split()
)
# Amber names plus the CHARMM histidine/tyrosine variants.
_PROTEIN_RESIDUES = _AMINO | frozenset("HSD HSE HSP TYM".split())
_MIN_MATCHED_CA = 10
_FIT_RMSD_TOL_NM = 0.01
_PPM_TIMEOUT_S = 900
_Z = np.array([0.0, 0.0, 1.0])


class OrientationError(RuntimeError):
    """PPM could not produce a transform worth applying."""


def _kabsch_rotation(x, ref):
    """Rotation R minimising ``|R(x - mean(x)) - (ref - mean(ref))|``."""
    xc = np.asarray(x, float) - np.mean(x, axis=0)
    yc = np.asarray(ref, float) - np.mean(ref, axis=0)
    u, _, vt = np.linalg.svd(xc.T @ yc)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ np.diag([1.0, 1.0, d]) @ u.T


def _rotation_angle_deg(rotation):
    """Rotation angle in degrees of a 3x3 rotation matrix."""
    from scipy.spatial.transform import Rotation
    # Quaternion magnitude: arccos of the trace loses precision near 0.
    return float(np.degrees(Rotation.from_matrix(np.asarray(rotation, float)).magnitude()))


def _packmol_memgen_dir():
    """Return the installed packmol_memgen directory, or None."""
    try:
        import importlib.util
        spec = importlib.util.find_spec("packmol_memgen")
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    return list(spec.submodule_search_locations)[0]


def _find_ppm():
    """Return a usable ``immers`` binary, or None.

    ``AUTOPATH_PPM`` is checked first; the ``immers`` shipped with packmol-memgen
    fails on every membrane run.
    """
    candidates = [os.environ.get("AUTOPATH_PPM"), shutil.which("immers")]
    amberhome = os.environ.get("AMBERHOME")
    if amberhome:
        candidates.append(os.path.join(amberhome, "bin", "immers"))
    pkg = _packmol_memgen_dir()
    if pkg:
        candidates.append(os.path.join(pkg, "lib", "ppm3", "immers"))
    for candidate in candidates:
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def _find_res_lib(ppm_path):
    """Return a non-empty ``res.lib``, or None.

    Non-empty is required: Fortran opens a missing file with ``status='unknown'``,
    creating it empty, and PPM then runs without residue data and exits 0.
    """
    candidates = [os.path.join(os.path.dirname(ppm_path), "res.lib")]
    pkg = _packmol_memgen_dir()
    if pkg:
        candidates.append(os.path.join(pkg, "lib", "ppm3", "res.lib"))
    amberhome = os.environ.get("AMBERHOME")
    if amberhome:
        candidates.extend(glob.glob(os.path.join(
            amberhome, "lib", "python*", "site-packages",
            "packmol_memgen", "lib", "ppm3", "res.lib")))
    for candidate in candidates:
        if os.path.isfile(candidate) and os.path.getsize(candidate) > 0:
            return candidate
    return None


def _write_ppm_input(topology, positions_nm, path):
    """Write a protein-only, hydrogen-free PDB for PPM; return its sorted chain IDs.

    Water is dropped because OpenMM writes ``HOH`` as ATOM records, which would put
    water chains in the chain list. Ligands are dropped so they cannot pull the
    hydrophobic belt off the protein.
    """
    modeller = Modeller(topology, np.asarray(positions_nm, float) * openmmunit.nanometer)
    drop = [r for r in modeller.topology.residues() if r.name not in _PROTEIN_RESIDUES]
    if drop:
        modeller.delete(drop)
    hydrogens = [a for a in modeller.topology.atoms()
                 if a.element is not None and a.element.symbol == "H"]
    if hydrogens:
        modeller.delete(hydrogens)
    if modeller.topology.getNumAtoms() == 0:
        raise OrientationError("no protein atoms to send to PPM")
    app.PDBFile.writeFile(modeller.topology, modeller.positions, path, keepIds=True)
    return sorted({c.id.strip() for c in modeller.topology.chains() if c.id.strip()})


def _ca_map(pdb_path):
    """Return ``{(chain, resSeq, icode): xyz_nm}`` for CA atoms, read by column.

    Keyed, not indexed: PPM does not return every record. Altlocs other than A are
    skipped so a residue is not matched against another conformer of itself.
    """
    out = {}
    with open(pdb_path) as handle:
        for line in handle:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            if line[12:16].strip() != "CA" or line[16] not in (" ", "A"):
                continue
            if line[17:20].strip() == "DUM":
                continue
            out[(line[21], line[22:26].strip(), line[26])] = np.array(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])]) / 10.0
    return out


def _recover_transform(input_pdb, output_pdb):
    """Recover the rigid transform PPM applied, by superposing matched CA atoms.

    Returns
    -------
    tuple
        ``(rotation, translation, rmsd)`` with ``new = old @ rotation.T + translation``,
        translation and rmsd in nm.

    Raises
    ------
    OrientationError
        Too few matched CA atoms, or the structure was bent or mirrored.
    """
    before, after = _ca_map(input_pdb), _ca_map(output_pdb)
    shared = sorted(set(before) & set(after))
    if len(shared) < _MIN_MATCHED_CA:
        raise OrientationError(
            f"PPM returned {len(shared)} matchable CA atoms (need {_MIN_MATCHED_CA}); it "
            "dropped, renamed or renumbered the structure")
    x = np.array([before[k] for k in shared])
    y = np.array([after[k] for k in shared])

    rotation = _kabsch_rotation(x, y)
    xc = (x - x.mean(axis=0)) @ rotation.T
    rmsd = float(np.sqrt(((xc - (y - y.mean(axis=0))) ** 2).sum(axis=1).mean()))
    if rmsd > _FIT_RMSD_TOL_NM:
        raise OrientationError(
            f"PPM did not move the structure rigidly: superposition RMSD {rmsd:.3f} nm "
            f"> {_FIT_RMSD_TOL_NM} nm")
    if np.linalg.det(rotation) <= 0 or not np.allclose(
            rotation @ rotation.T, np.eye(3), atol=1e-6):
        raise OrientationError("PPM implied a reflection rather than a rotation")
    return rotation, -x.mean(axis=0) @ rotation.T + y.mean(axis=0), rmsd


def _dum_z_angstrom(pdb_path):
    """Return z (A) of every ``DUM`` boundary atom in a PPM output PDB.

    Parsed by hand: PPM's DUM records are truncated and MDAnalysis mis-reads them.
    """
    zs = []
    with open(pdb_path) as handle:
        for line in handle:
            if not line.startswith(("ATOM", "HETATM")) or line[17:20].strip() != "DUM":
                continue
            try:
                zs.append(float(line[46:54]))
            except ValueError:
                floats = []
                for tok in line[30:].split():
                    try:
                        floats.append(float(tok))
                    except ValueError:
                        break
                if len(floats) < 3:
                    raise OrientationError(f"unreadable PPM DUM record: {line.rstrip()!r}")
                zs.append(floats[2])
    return zs


def _thickness_angstrom(pdb_path):
    """Return the membrane thickness (A) from PPM's ``DUM`` boundary atoms."""
    zs = _dum_z_angstrom(pdb_path)
    if len(zs) < 2:
        raise OrientationError(
            f"PPM output has {len(zs)} DUM boundary atoms (need 2); cannot "
            "read the membrane thickness")
    return float(max(zs) - min(zs))


def orient_to_membrane(pdb_in, pdb_out, n_term="in", work_dir=None):
    """Rotate a membrane protein upright with PPM and write the result.

    The transform is recovered by superposing PPM's output onto the input over
    matched CA atoms, then applied to every atom of ``pdb_in`` (water, ligands and
    ions included). PPM's own reported normal is never read.

    Parameters
    ----------
    pdb_in : str
        Input PDB.
    pdb_out : str
        Oriented PDB, written without a unit cell. Not written if no move is needed.
    n_term : {"in", "out"}
        Side of the membrane the N-terminus is on; sets the sign of z.
    work_dir : str, optional
        Where ``ppm.log`` is written. Defaults to the current directory.

    Returns
    -------
    dict
        ``rotation`` (3x3 nested list), ``translation`` (length-3 list, A),
        ``thickness_A``, ``tilt_deg`` (angle between membrane normal and z) and
        ``applied``. ``applied`` is False only when both the rotation and the
        translation are negligible, so tilt alone does not decide it. Convention: ``new = old @ rotation.T + translation``.

    Raises
    ------
    ValueError
        ``n_term`` is not ``"in"`` or ``"out"``.
    OrientationError
        PPM or its res.lib is missing, or PPM failed or returned an unusable result.
    """
    if n_term not in ("in", "out"):
        raise ValueError(f"n_term must be 'in' or 'out', got {n_term!r}")
    work_dir = work_dir or "."
    os.makedirs(work_dir, exist_ok=True)

    exe = _find_ppm()
    if exe is None:
        raise OrientationError(
            "no usable PPM 'immers' binary found. Set AUTOPATH_PPM to a working build; "
            "see docs/install.md.")
    res_lib = _find_res_lib(exe)
    if res_lib is None:
        raise OrientationError(
            "found 'immers' but no non-empty res.lib; PPM would run with an empty "
            "residue dictionary and still exit 0")

    pdb = app.PDBFile(pdb_in)
    positions = np.array(pdb.positions.value_in_unit(openmmunit.nanometer))

    # PPM writes fixed filenames, so give it a private directory (no os.chdir).
    tmp = tempfile.mkdtemp(prefix="ppm_", dir=work_dir)
    try:
        ppm_pdb = os.path.join(tmp, "ppm3tmp.pdb")
        chains = _write_ppm_input(pdb.topology, positions, ppm_pdb)
        shutil.copy(res_lib, os.path.join(tmp, "res.lib"))
        inp = os.path.join(tmp, "ppm.inp")
        with open(inp, "w") as handle:
            handle.write("2\nno\nppm3tmp.pdb\n1\n    \nplanar\n{}\n{}\n".format(
                n_term, ",".join(chains)))

        log_path = os.path.join(work_dir, "ppm.log")
        try:
            with open(inp) as stdin, open(log_path, "w") as stdout:
                subprocess.run([exe], cwd=tmp, stdin=stdin, stdout=stdout,
                               stderr=subprocess.STDOUT, timeout=_PPM_TIMEOUT_S,
                               check=False)
        except subprocess.TimeoutExpired as exc:
            raise OrientationError(f"PPM timed out after {_PPM_TIMEOUT_S} s") from exc
        except OSError as exc:
            raise OrientationError(f"could not run {exe}: {exc}") from exc

        with open(log_path, errors="replace") as handle:
            log = handle.read()
        if "Peripheral protein" in log:
            raise OrientationError(
                "PPM says this is a peripheral protein; addMembrane cannot place a "
                "monotopic protein meaningfully")
        ppm_out = os.path.join(tmp, "ppm3tmpout.pdb")
        if not os.path.isfile(ppm_out):
            raise OrientationError(
                f"PPM wrote no output. Log tail: {' '.join(log.split()[-40:])}")

        thickness = _thickness_angstrom(ppm_out)
        rotation, translation_nm, _ = _recover_transform(ppm_pdb, ppm_out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # No z re-centring: PPM places its boundary planes symmetric about z=0, as addMembrane does.
    tilt = float(np.degrees(np.arccos(np.clip(rotation[2, 2], -1.0, 1.0))))
    result = {
        "rotation": rotation.tolist(),
        "translation": (translation_nm * 10.0).tolist(),
        "thickness_A": thickness,
        "tilt_deg": tilt,
        "applied": False,
    }
    # A pure shift or spin about z still matters, so only skip an identity transform.
    if _rotation_angle_deg(rotation) < 0.01 and float(np.abs(translation_nm).max()) < 1e-4:
        logger.info("Structure already upright in the membrane frame; nothing written.")
        return result

    moved = positions @ rotation.T + translation_nm
    pdb.topology.setPeriodicBoxVectors(None)  # a rotation invalidates the old cell
    with open(pdb_out, "w") as handle:
        app.PDBFile.writeFile(pdb.topology, moved * openmmunit.nanometer, handle, keepIds=True)
    result["applied"] = True
    logger.info(f"Rotated {tilt:.1f} deg onto the membrane normal; wrote {pdb_out}.")
    return result

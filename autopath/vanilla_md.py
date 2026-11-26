import time
import math
from copy import deepcopy

from openmm import *
from openmm.app import *
import openmm.unit as openmmunit

from autopath.utils import *
from autopath.customForces import add_harmonic_restraints

import logging
logger = logging.getLogger(__name__)

class VanillaMD:
    """Unbiased (plain) MD runner for AutoPath production simulations.

    Runs a standard NVT Langevin MD simulation, optionally with harmonic
    positional restraints on a subset of atoms (e.g. protein Cα). Outputs
    trajectory, checkpoint, system XML, and a final PDB.

    Parameters
    ----------
    system : openmm.System
        OpenMM System object containing all force field terms.
    topology : openmm.app.Topology
        OpenMM topology of the full system.
    restrained_atoms : list of int, optional
        Atom indices to restrain with harmonic positional restraints during
        the simulation. Typically protein Cα atoms. ``None`` disables restraints.
    timestep : float, optional
        Integration timestep in picoseconds. Default is 0.004 ps (4 fs),
        enabled by hydrogen-mass repartitioning.
    temperature : float, optional
        Simulation temperature in Kelvin.
    save_freq : int, optional
        Interval (in steps) between checkpoint and trajectory saves.
        Default 25 000 (0.1 ns at 4 fs).
    out_dir : str, optional
        Directory where trajectory, checkpoint, system XML, and PDB are written.
    platform : str, optional
        OpenMM platform name or ``"fastest"`` to auto-select the best
        available platform.
    verbose : int, optional
        Verbosity level passed to the trajectory reporter (0 = silent,
        higher values add more output columns).
    """

    def __init__(
        self,
        system: str = None,
        topology: str = None,
        restrained_atoms: list[int] = None,
        timestep: float = 0.004,  # 4 fs timestep — safe with HMR
        temperature: float = 300,
        save_freq: int = 25000,
        out_dir: str = "MD",
        platform: str = "fastest",
        verbose: int = 2,
    ):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)

        self.system = system
        self.topology = topology

        self.restrained_atoms = restrained_atoms

        self.timestep = timestep * openmmunit.picoseconds
        self.temperature = temperature * openmmunit.kelvin

        self.save_freq = save_freq

        self.verbose = verbose
        self.platform = select_platform(platform)

        return

    def run(
        self,
        checkpoint_file: str = None,
        pdb_file: str = None,
        state_file: str = None,
        run_id: str = None,
        MD_time: int = 10,
        restart_velocities: bool = False,
        seed_every: float = None,
    ):
        """Run a production MD simulation.

        Loads initial state from a checkpoint or PDB, optionally applies
        harmonic positional restraints, and integrates for the requested
        simulation time.

        Parameters
        ----------
        checkpoint_file : str, optional
            Path to a binary OpenMM checkpoint file. Takes precedence over
            ``pdb_file``. Checkpoints are platform/device specific; prefer
            ``state_file`` when the hardware may differ.
        state_file : str, optional
            Path to a portable OpenMM State XML (written by ``save_simulation``).
            Takes precedence over both other options.
        pdb_file : str, optional
            Path to a PDB file used to set initial positions and box vectors
            when no checkpoint is available. Velocities are initialised at
            ``temperature``.
        run_id : str, optional
            Label used as a prefix for all output files written to
            ``self.out_dir``.
        MD_time : int, optional
            Total simulation time in nanoseconds.
        restart_velocities : bool, optional
            When True, reassign velocities from a Maxwell–Boltzmann
            distribution at ``temperature`` after loading the initial state.
        seed_every : float, optional
            Nanoseconds between saved states. Writes
            ``MD_<run_id>_seed_<NN>.xml`` (NN from 01), each loadable via
            ``state_file``. Rounded to the nearest whole number of steps.
            None writes none.

        Returns
        -------
        None
            Checkpoint, system XML, trajectory, and final PDB are written to
            ``self.out_dir``.
        """

        start_time = time.monotonic()

        MD_steps = math.ceil(MD_time / self.timestep.value_in_unit(openmmunit.picoseconds) * 1000.0)

        seed_steps = None
        if seed_every is not None:
            seed_steps = round(seed_every / self.timestep.value_in_unit(openmmunit.picoseconds) * 1000.0)
            if seed_steps < 1:
                raise ValueError(f"seed_every={seed_every} ns must be at least one timestep.")

        logger.debug("Setting up the integrator..")
        integrator = LangevinMiddleIntegrator(
            self.temperature, 1 / openmmunit.picoseconds, self.timestep
        )

        # Restrain a copy: self.system stays clean for later runs and for the saved XML
        system = deepcopy(self.system)
        simulation = Simulation(self.topology, system, integrator, self.platform)

        if state_file is not None:
            # Not loadState: it restores global parameters by name, keeping stale values.
            logger.info(f"Setting state from portable XML state file {state_file}")
            with open(state_file) as f:
                state = XmlSerializer.deserialize(f.read())
            simulation.context.setPeriodicBoxVectors(*state.getPeriodicBoxVectors())
            simulation.context.setPositions(state.getPositions())
            simulation.context.setVelocities(state.getVelocities())
        elif checkpoint_file is None and pdb_file is None:
            raise ValueError("Either pdb_file, checkpoint_file or state_file must be provided to set initial positions.")
        elif checkpoint_file is None and pdb_file is not None:
            logger.info(f"Setting positions and box vectors from PDB file {pdb_file}")
            pdb = PDBFile(pdb_file)
            simulation.context.setPositions(pdb.getPositions())
            simulation.context.setPeriodicBoxVectors(*pdb.topology.getPeriodicBoxVectors())
            simulation.context.setVelocitiesToTemperature(self.temperature)

        elif checkpoint_file is not None and pdb_file is None:
            logger.info(f"Loading checkpoint from {checkpoint_file}")
            simulation.loadCheckpoint(checkpoint_file)
        else:
            # Both provided: checkpoint takes precedence.
            logger.warning("Both checkpoint_file and pdb_file were provided. Using checkpoint_file.")
            simulation.loadCheckpoint(checkpoint_file)

        if restart_velocities:
            logger.info(f"Resetting velocities to temperature {self.temperature}..")
            simulation.context.setVelocitiesToTemperature(self.temperature)

        input_positions = simulation.context.getState(getPositions=True).getPositions()
        if self.restrained_atoms is not None:
            add_harmonic_restraints(
                system,
                input_positions,
                self.topology,
                self.restrained_atoms,
                10,
                "k_restraint_MD",
                14,
            )

        simulation.context.reinitialize(preserveState=True)

        add_reporters(
            simulation, self.out_dir, f"MD_{run_id}", MD_steps, self.save_freq, self.verbose
        )

        if seed_steps is None:
            simulation.step(MD_steps)
        else:
            n_seeds, remainder = divmod(MD_steps, seed_steps)
            for i in range(1, n_seeds + 1):
                simulation.step(seed_steps)
                simulation.saveState(f"{self.out_dir}/MD_{run_id}_seed_{i:02d}.xml")
            simulation.step(remainder)

        final_positions = simulation.context.getState(getPositions=True).getPositions()
        # Persist correct box vectors to the PDB so downstream tools read the right unit cell.
        self.topology.setPeriodicBoxVectors(
            simulation.context.getState(getPositions=True).getPeriodicBoxVectors()
        )
        save_simulation(simulation, f"{self.out_dir}/MD_{run_id}_checkpoint")
        save_system(self.system, f"{self.out_dir}/MD_{run_id}_system.xml")
        save_pdb(self.topology, final_positions, f"{self.out_dir}/MD_{run_id}.pdb")

        simulation_time = time.monotonic() - start_time
        logger.info(f"Finished MD {run_id} in {simulation_time/60:.2f} min.")

        return

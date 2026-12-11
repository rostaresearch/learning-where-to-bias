"""
Minimal protein RL environment for the BC + DAgger Transformer port.

Same API as the analytical Env2D: reset() / step(action) / observe().
Under the hood: OpenMM with the KRAS·GDP·Pi·Mg system, 1-D Gaussian bias
on |r_P - r_Mg| (CV1). No mechanism reward, no multi-contact bookkeeping
— just CV1 distance from target plus bias cost. BC/DAgger don't need a
rich reward signal because expert labels do the actual training.

State (6-D, parallels Env2D):
    [CV1_A_norm,
     dist_from_target_norm,
     prev_amp_norm,
     prev_sigma_norm,
     prev_offset_norm,
     n_actions_norm]

Action (3-D, continuous in [-1, 1]):
    a[0]: amp_kcal in   [1.0, 4.0]   (well below the 12.55 ridge of the
                                       analytical case is a different scale —
                                       here it must overcome the bound basin
                                       which is ~5-10 kT deep; 4 kcal/mol ~= 7kT
                                       is the IMPROVEMENTS.md ceiling)
    a[1]: sigma_A in   [0.3, 1.0]
    a[2]: offset_A in  [-1.2, +1.2]  (signed: <0 = behind particle, >0 = ahead)

Reward (loose — used for diagnostics, not for BC):
    +10 * (CV1_after - CV1_before)         # encourage outward progress
    -0.05 * amp                              # mild bias cost
    -0.2 step penalty
    +100 if CV1_after >= TARGET_A (unbound)
"""
import os
import uuid
from types import SimpleNamespace
import numpy as np
import openmm
import openmm.unit as unit
import openmm.app as omm_app

# ---- system constants (verbatim from v5 and Arash) ----
# Input location: prefer an arash_protein_src/ subdir if present (original
# layout), else fall back to this src/ dir (where the local copies live).
# Override with PROTEIN_INPUT_ROOT. NOTE: toppar.str needs a sibling toppar/
# dir of CHARMM param files in the same directory for createSystem() to work.
_HERE = os.path.dirname(__file__)
_INPUT_ROOT = os.environ.get(
    "PROTEIN_INPUT_ROOT",
    os.path.join(_HERE, "arash_protein_src")
    if os.path.isdir(os.path.join(_HERE, "arash_protein_src")) else _HERE)
PSF_FILE  = os.path.join(_INPUT_ROOT, "step3_input.psf")
PDB_FILE  = os.path.join(_INPUT_ROOT, "traj_0.restart.pdb")
TOPPAR    = os.path.join(_INPUT_ROOT, "toppar.str")

ATOM1_INDEX = 7799   # Mg
ATOM2_INDEX = 7840   # P of HETC (H2PO4)

START_CV1_A = 3.32
TARGET_A    = 12.00  # push deeper — past Zhengyu's 8.5 unbound threshold,
                     # so the unbound state is reached and Fisher features can
                     # be measured cleanly there (was 8.0)
TARGET_RADIUS_A = 0.60
MAX_ACTIONS_PER_EPISODE = 80   # was 50; need more steps for the deeper push

# MD config (cut down from Arash's full setup for tractable training time)
PROPAGATION_STEPS = 5000           # 10 ps per action chunk at dt=2fs
DCDFREQ           = 40             # record CV1 every 40 MD steps
STEPSIZE          = 0.002 * unit.picoseconds
T_KELVIN          = 300.0
FRIC              = 1.0 / unit.picoseconds
NONBONDED_CUTOFF  = 1.0 * unit.nanometer
SWITCH_DISTANCE   = 0.9 * unit.nanometer   # LJ switching for PME
# Periodic box edge. The CHARMM PDB ships CRYST1 = 0, so we set it explicitly.
# 101 A cube recovered from the solvent extent (water bbox 101.0 A, density
# ~0.99 g/cm^3 at this edge -> the box the system was actually equilibrated in).
BOX_EDGE_NM       = 10.1

# Backbone-restraint k (kcal/mol/nm^2 mapped to OpenMM units below)
BACKBONE_K        = 100.0
# Exclude reactive loops from the restraint (P-loop 12-20, T-loop 33-37, switch-II 60-65)
LOOP_RESIDUES_TO_FREE = list(range(12, 21)) + list(range(33, 38)) + list(range(60, 66))

# ---- action / state sizes (same dim names as analytical env) ----
STATE_DIM  = 6
ACTION_DIM = 3
ACTION_LOW  = np.array([1.0, 0.3, -1.5], dtype=np.float32)
ACTION_HIGH = np.array([6.0, 1.0,  1.5], dtype=np.float32)


def _read_params(filename):
    par_files = []
    with open(filename) as f:
        for line in f:
            s = line.split('!')[0].strip()
            if s:
                par_files.append(s)
    # The toppar.str file lists paths relative to its own directory
    here = os.path.dirname(os.path.abspath(filename))
    par_files = [p if os.path.isabs(p) else os.path.join(here, p) for p in par_files]
    return omm_app.CharmmParameterSet(*par_files)


def _add_backbone_posres(system, psf, pdb, k_kcal_per_mol_nm2, skip_indices):
    """Position restraint on backbone N/CA/C atoms, *excluding* residues in skip_indices.
    Returns the force for reference."""
    skip = set(skip_indices)
    # Convert k from kcal/mol/nm^2 to kJ/mol/nm^2 internally
    k_kj = k_kcal_per_mol_nm2 * 4.184
    force = openmm.CustomExternalForce("k*((x-x0)^2 + (y-y0)^2 + (z-z0)^2)")
    force.addGlobalParameter("k", k_kj)
    for n in ("x0", "y0", "z0"):
        force.addPerParticleParameter(n)
    n_added = 0
    for i, pos in enumerate(pdb.positions):
        if i in skip:
            continue
        a = psf.atom_list[i]
        if a.name in ("N", "CA", "C"):
            xyz = pos.value_in_unit(unit.nanometer)
            force.addParticle(i, xyz)
            n_added += 1
    system.addForce(force)
    return force, n_added


def _resolve_loop_atom_indices(psf, pdb, segid_filter="PROA"):
    """Return atom indices of backbone N/CA/C for the loop residues we want to free.
    CharmmPsfFile residues have `idx` (1-indexed sequential) and `system` (segid)."""
    out = set()
    target = set(LOOP_RESIDUES_TO_FREE)
    for i, atom in enumerate(psf.atom_list):
        r = getattr(atom, "residue", None)
        if r is None:
            continue
        if segid_filter and getattr(r, "system", None) != segid_filter:
            continue
        if r.idx in target and atom.name in ("N", "CA", "C"):
            out.add(i)
    return out


def _make_platform():
    names = [openmm.Platform.getPlatform(i).getName()
             for i in range(openmm.Platform.getNumPlatforms())]
    for p in ("CUDA", "OpenCL", "CPU"):
        if p in names:
            return openmm.Platform.getPlatformByName(p), p
    raise RuntimeError(f"No usable OpenMM platform; available={names}")


def _propagate(simulation, steps, dcdfreq, atom1, atom2):
    """Run MD; return CV1 trace, final positions, final velocities."""
    cv1_traj = []
    n_blocks = max(1, steps // dcdfreq)
    for _ in range(n_blocks):
        simulation.integrator.step(dcdfreq)
        state = simulation.context.getState(getPositions=True, getVelocities=True)
        pos_nm = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        pos_A = np.asarray(pos_nm, dtype=float) * 10.0
        cv1 = float(np.linalg.norm(pos_A[atom1] - pos_A[atom2]))
        cv1_traj.append(cv1)
    fs = simulation.context.getState(getPositions=True, getVelocities=True)
    return (np.asarray(cv1_traj, dtype=float),
            fs.getPositions(asNumpy=True),
            fs.getVelocities(asNumpy=True))


class ProteinEnv:
    """Minimal protein env, same API as analytical Env2D."""

    # Number of pre-allocated Gaussian-hill slots per bias family (6.1). Equal to
    # the episode length here; subclasses with a different length override it.
    N_BIAS_SLOTS = MAX_ACTIONS_PER_EPISODE

    def __init__(self, rng=None, verbose=True):
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.verbose = verbose

        self.platform, self.platform_name = _make_platform()
        if verbose:
            print(f"[env] OpenMM platform: {self.platform_name}")

        self.psf = omm_app.CharmmPsfFile(PSF_FILE)
        self.pdb = omm_app.PDBFile(PDB_FILE)
        self.params = _read_params(TOPPAR)

        # Periodic box (see BOX_EDGE_NM). The shipped CRYST1 is zeroed, so set it here.
        self.psf.setBox(BOX_EDGE_NM * unit.nanometer,
                        BOX_EDGE_NM * unit.nanometer,
                        BOX_EDGE_NM * unit.nanometer)

        # Center the system in the primary periodic cell. The shipped restart is
        # centered on the origin (-50..+50 A); under PBC the absolute-coordinate
        # backbone restraints would reference the un-wrapped frame while dynamics
        # sees wrapped coords, giving a ~box-length displacement per atom and a
        # catastrophic restraint energy. Shifting to 0..L keeps the reference and
        # the simulation frame identical. All CVs are distance-based, so the shift
        # is physically inert.
        _raw = np.asarray(self.pdb.getPositions().value_in_unit(unit.nanometer))
        _shift = BOX_EDGE_NM / 2.0 - _raw.mean(axis=0)
        self._init_positions = unit.Quantity(_raw + _shift, unit.nanometer)

        base_system = self.psf.createSystem(
            self.params,
            nonbondedMethod=omm_app.PME,          # was CutoffNonPeriodic (no PBC/long-range)
            nonbondedCutoff=NONBONDED_CUTOFF,
            switchDistance=SWITCH_DISTANCE,
            constraints=omm_app.HBonds,           # was None -> unstable at dt=2 fs
        )
        # Skip the reactive loops + the two CV atoms
        loop_skip = _resolve_loop_atom_indices(self.psf, self.pdb)
        skip_indices = loop_skip | {ATOM1_INDEX, ATOM2_INDEX}
        # posres reference must be in the shifted (primary-cell) frame
        force, n_added = _add_backbone_posres(
            base_system, self.psf, SimpleNamespace(positions=self._init_positions),
            BACKBONE_K, skip_indices)
        if verbose:
            print(f"[env] backbone-restraint atoms: {n_added}  (loop free: {len(loop_skip)})")
        # Serialise the PURE base (PBC/PME/HBonds, no bias slots) BEFORE adding the
        # bias force, so external unbiased builders (collect_protein_trajs,
        # extend_ras_unbiased_sw) and _build_system_with_biases() inherit the fix.
        self.base_system_xml = openmm.XmlSerializer.serialize(base_system)

        # NVT: the box is already equilibrated (rho~0.99 g/cm^3). A barostat would
        # fight the absolute-coordinate backbone restraints, so volume is held fixed.
        # For NPT, uncomment (and expect posres/box coupling):
        # base_system.addForce(openmm.MonteCarloBarostat(1 * unit.bar, T_KELVIN * unit.kelvin))

        # ---- 6.1: persistent bias force(s) + one persistent context ----
        # Each CV's Gaussian hills live in a single CustomBondForce carrying
        # N_BIAS_SLOTS inert (A=0) bonds; each action activates the next slot in
        # place via updateParametersInContext -- no XML deserialise / Context rebuild.
        # Subclasses (e.g. the Mg-shell 2-CV env) override _install_bias_forces to
        # register additional hill families into this same persistent context.
        self._install_bias_forces(base_system)

        # The single Simulation reused for this env's entire lifetime.
        self.integrator = openmm.LangevinIntegrator(T_KELVIN * unit.kelvin, FRIC, STEPSIZE)
        self.sim = omm_app.Simulation(self.psf.topology, base_system,
                                      self.integrator, platform=self.platform)

        # One-time minimization at __init__ — its output is the cached reset() state.
        if verbose:
            print("[env] running one-time energy minimization...")
        self.sim.context.setPositions(self._init_positions)
        self.sim.minimizeEnergy(maxIterations=100)
        st = self.sim.context.getState(getPositions=True)
        self._cached_init_positions = st.getPositions(asNumpy=True)
        pos_A = np.asarray(self._cached_init_positions.value_in_unit(unit.nanometer)) * 10.0
        self._cached_init_cv1 = float(np.linalg.norm(pos_A[ATOM1_INDEX] - pos_A[ATOM2_INDEX]))
        if verbose:
            print(f"[env] initial CV1 (post-min) = {self._cached_init_cv1:.2f} A")

        # episode state
        self.current_positions = self._cached_init_positions
        self.current_velocities = None
        self.current_cv1 = self._cached_init_cv1
        self.prev_cv1 = self._cached_init_cv1
        self.biases = []  # list of (amp_kcal, sigma_A, center_A)
        self.last_action_norm = np.zeros(ACTION_DIM, dtype=np.float32)
        self.action_count = 0
        self.done = False

    # ---- persistent bias-slot machinery (6.1) ----
    @staticmethod
    def _make_slot_force(atom_i, atom_j, n_slots):
        """A CustomBondForce of n_slots inert Gaussian hills on (atom_i, atom_j)."""
        f = openmm.CustomBondForce("A*exp(-(r-mu)^2/(2*sg^2))")
        for _p in ("A", "mu", "sg"):            # A kJ/mol, mu/sg nm
            f.addPerBondParameter(_p)
        for _ in range(n_slots):
            f.addBond(atom_i, atom_j, [0.0, 0.5, 0.05])
        return f

    def _install_bias_forces(self, base_system):
        """Install the CV1 (Mg-P) hill family. Called once, BEFORE the context is
        built. Subclasses override to append more families (calling super() first)."""
        self._bias_force = self._make_slot_force(ATOM1_INDEX, ATOM2_INDEX, self.N_BIAS_SLOTS)
        base_system.addForce(self._bias_force)
        self._bias_forces = [(self._bias_force, ATOM1_INDEX, ATOM2_INDEX)]

    @staticmethod
    def _set_slot(force, atom_i, atom_j, k, amp_kcal, center_A, sigma_A):
        """Activate hill k. amp in kcal/mol, center/sigma in Angstrom (-> kJ, nm)."""
        force.setBondParameters(k, atom_i, atom_j,
                                [amp_kcal * 4.184, center_A / 10.0,
                                 max(1e-6, sigma_A / 10.0)])

    def _reset_bias_slots(self):
        """Deactivate every hill in every bias family, in the live context."""
        for (f, i, j) in self._bias_forces:
            for k in range(f.getNumBonds()):
                f.setBondParameters(k, i, j, [0.0, 0.5, 0.05])
            f.updateParametersInContext(self.sim.context)

    def _build_system_with_biases(self):
        system = openmm.XmlSerializer.deserialize(self.base_system_xml)
        for (amp, sig, ctr) in self.biases:
            uid = uuid.uuid4().hex[:8]
            A, mu, sg = f"A_{uid}", f"mu_{uid}", f"sg_{uid}"
            cf = openmm.CustomBondForce(f"{A}*exp(-((r-{mu})^2)/(2*{sg}^2))")
            cf.addGlobalParameter(A, amp * 4.184)
            cf.addGlobalParameter(mu, ctr / 10.0)
            cf.addGlobalParameter(sg, max(1e-6, sig / 10.0))
            cf.addBond(ATOM1_INDEX, ATOM2_INDEX)
            system.addForce(cf)
        return system

    def _action_to_bias(self, action_norm):
        """[-1,1]^3 -> (amp_kcal, sigma_A, center_A). center = current_cv1 + offset."""
        a = np.clip(np.asarray(action_norm, dtype=float), -1.0, 1.0)
        u = 0.5 * (a + 1.0)
        amp    = ACTION_LOW[0] + u[0] * (ACTION_HIGH[0] - ACTION_LOW[0])
        sigma  = ACTION_LOW[1] + u[1] * (ACTION_HIGH[1] - ACTION_LOW[1])
        offset = ACTION_LOW[2] + u[2] * (ACTION_HIGH[2] - ACTION_LOW[2])
        center = self.current_cv1 + offset
        return float(amp), float(sigma), float(center)

    def reset(self):
        # Deactivate every bias slot in the live context, then restore the cached
        # minimized structure and fresh thermal velocities (no Context rebuild).
        self._reset_bias_slots()
        self.sim.context.setPositions(self._cached_init_positions)
        self.sim.context.setVelocitiesToTemperature(
            T_KELVIN * unit.kelvin, int(self.rng.integers(1, 2**31 - 1)))
        self.current_positions = self._cached_init_positions
        self.current_velocities = None
        self.current_cv1 = self._cached_init_cv1
        self.prev_cv1    = self._cached_init_cv1
        self.biases = []
        self.last_action_norm = np.zeros(ACTION_DIM, dtype=np.float32)
        self.action_count = 0
        self.done = False
        return self.observe()

    def observe(self):
        cv1_norm = (self.current_cv1 - START_CV1_A) / (TARGET_A - START_CV1_A)
        dist_from_target_norm = (TARGET_A - self.current_cv1) / (TARGET_A - START_CV1_A)
        return np.array([
            cv1_norm,
            dist_from_target_norm,
            self.last_action_norm[0],  # last amp (normalized [-1,1])
            self.last_action_norm[1],  # last sigma
            self.last_action_norm[2],  # last offset
            self.action_count / MAX_ACTIONS_PER_EPISODE,
        ], dtype=np.float32)

    def distance_to_target(self):
        """Returns |TARGET_A - CV1| in Angstroms. Same name as analytical env for compat."""
        return abs(TARGET_A - self.current_cv1)

    def step(self, action_norm):
        a = np.clip(np.asarray(action_norm, dtype=float), -1.0, 1.0).astype(np.float32)
        amp, sigma, center = self._action_to_bias(a)
        self.biases.append((amp, sigma, center))

        cv1_before = self.current_cv1

        # Activate this action's Gaussian in the persistent context. Velocities carry
        # over naturally across actions; the whole episode reuses one context.
        slot = min(self.action_count, self.N_BIAS_SLOTS - 1)
        self._set_slot(self._bias_force, ATOM1_INDEX, ATOM2_INDEX, slot, amp, center, sigma)
        self._bias_force.updateParametersInContext(self.sim.context)

        cv1_traj, final_pos, final_vel = _propagate(self.sim, PROPAGATION_STEPS, DCDFREQ,
                                                     ATOM1_INDEX, ATOM2_INDEX)
        self.current_positions = final_pos
        self.current_velocities = final_vel
        self.current_cv1 = float(cv1_traj[-1]) if len(cv1_traj) else cv1_before

        progress = (self.current_cv1 - cv1_before) * 10.0
        bias_cost = -0.05 * amp
        step_pen = -0.2
        reached = self.current_cv1 >= TARGET_A - TARGET_RADIUS_A
        target_bonus = 100.0 if reached else 0.0
        shaping = max(0.0, 2.0 * (3.0 - abs(TARGET_A - self.current_cv1)))

        reward = float(progress + bias_cost + step_pen + shaping + target_bonus)

        self.action_count += 1
        self.last_action_norm = a
        self.done = bool(reached) or self.action_count >= MAX_ACTIONS_PER_EPISODE
        self.prev_cv1 = self.current_cv1

        info = {
            "cv1_before": cv1_before,
            "cv1_after":  self.current_cv1,
            "amp":        amp,
            "sigma":      sigma,
            "center":     center,
            "reached":    reached,
            "cv1_traj":   cv1_traj.tolist(),
            "n_biases":   len(self.biases),
        }
        return self.observe(), reward, self.done, info

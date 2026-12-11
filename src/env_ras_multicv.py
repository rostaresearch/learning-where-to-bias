"""Ras GTP→GDP environment v3 — multi-CV Fisher bias.

Lesson from v1 (R68-E37 gentle) and v2 (R68-E37 deeper): biasing a SINGLE
distance, no matter how hard, doesn't drive the concerted SW1/SW2
rearrangement that defines the GDP-bound state — the moment bias is
removed, the system snaps back to GTP-like.

Edina's MFPT orchestrator (ras_lda_auto5/) works because it biases on
**15 Fisher-discriminative inter-residue distances simultaneously**, with
the bias acting on the *collective* CV (signed sum of remaining deltas).
This env ports her iter_10 features + targets and drives the same
collective CV down with policy-chosen Gaussians.

Collective CV (scalar):
    CV = Σᵢ wᵢ · (dᵢ - targetᵢ),    wᵢ = -sign(targetᵢ - startᵢ)
    → starts at +Σᵢ |targetᵢ - startᵢ| ≈ 30 Å initially; should reach 0
      when all 15 distances have hit their GDP targets.

Bias = Gaussian on this scalar (same API as env_ras_g2g but on a much
richer collective coordinate).

Files required in ~/rl_workspace/ras_g2g_src/:
  md_bistable_pairs.npy   — (15, 2) int atom indices (1-based? 0-based? assume 0-based)
  md_bistable_targets.npy — (15,)   GDP target distances in Å
  md_bistable_starts.npy  — (15,)   starting distances in Å (for sign convention)
"""
import os, uuid
import numpy as np
import openmm
import openmm.unit as unit
import openmm.app as omm_app

ROOT = os.path.expanduser("~/rl_workspace/ras_g2g_src")
PSF_FILE = os.path.join(ROOT, "step3_input.psf")
PDB_FILE = os.path.join(ROOT, "start_initial.pdb")
TOPPAR   = os.path.join(ROOT, "toppar.str")

PAIRS_NPY   = os.path.join(ROOT, "md_bistable_pairs.npy")
TARGETS_NPY = os.path.join(ROOT, "md_bistable_targets.npy")
STARTS_NPY  = os.path.join(ROOT, "md_bistable_starts.npy")

TARGET_CV_A     = 2.00     # collective CV reaches near 0 when all 15 distances close to target
TARGET_RADIUS_A = 1.00
MAX_ACTIONS_PER_EPISODE = 60
PROPAGATION_STEPS = 3000
DCDFREQ           = 60
STEPSIZE          = 0.002 * unit.picoseconds
T_KELVIN          = 298.15
FRIC              = 10.0 / unit.picoseconds
NONBONDED_CUTOFF  = 1.0 * unit.nanometer

STATE_DIM  = 6
ACTION_DIM = 3
# Higher amp ceiling: the collective CV has scale ~30 Å initially; we need
# enough push per Gaussian to actually move it (Edina's harmonic was k=20
# kJ/mol/Å² which integrates to large total energy at large CV).
ACTION_LOW  = np.array([2.0, 0.7, -3.0], dtype=np.float32)
ACTION_HIGH = np.array([50.0, 6.0, 8.0], dtype=np.float32)


def _read_params(filename):
    par_files = []
    with open(filename) as f:
        for line in f:
            s = line.split('!')[0].strip()
            if s: par_files.append(s)
    here = os.path.dirname(os.path.abspath(filename))
    par_files = [p if os.path.isabs(p) else os.path.join(here, p) for p in par_files]
    return omm_app.CharmmParameterSet(*par_files)


def _make_platform():
    names = [openmm.Platform.getPlatform(i).getName()
             for i in range(openmm.Platform.getNumPlatforms())]
    forced = os.environ.get("OPENMM_PLATFORM")
    if forced and forced in names:
        return openmm.Platform.getPlatformByName(forced), forced
    for p in ("CUDA", "OpenCL", "CPU"):
        if p in names:
            return openmm.Platform.getPlatformByName(p), p
    raise RuntimeError(f"No usable OpenMM platform; available={names}")


def _collective_cv(positions_A, pairs, targets_A, weights):
    """CV = Σᵢ wᵢ · (dᵢ - targetᵢ).  weights = -sign(target - start)."""
    d_now = np.linalg.norm(positions_A[pairs[:, 0]] - positions_A[pairs[:, 1]], axis=1)
    return float(np.sum(weights * (d_now - targets_A))), d_now


class RasMultiCVEnv:
    """Multi-CV Fisher-feature env. Drive collective CV from ~+30 to ~0."""

    def __init__(self, rng=None, verbose=True):
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.platform, self.platform_name = _make_platform()
        if verbose:
            print(f"[ras-mcv-env] OpenMM platform: {self.platform_name}")

        self.psf = omm_app.CharmmPsfFile(PSF_FILE)
        self.pdb = omm_app.PDBFile(PDB_FILE)
        self.params = _read_params(TOPPAR)

        self.pairs   = np.load(PAIRS_NPY).astype(int)
        self.targets = np.load(TARGETS_NPY).astype(float)
        self.starts_ref = np.load(STARTS_NPY).astype(float)
        n = len(self.pairs)
        delta_ref = self.targets - self.starts_ref
        self.weights = -np.sign(delta_ref).astype(float)  # so initial CV > 0
        if verbose:
            print(f"[ras-mcv-env] Loaded {n} Fisher pairs; |delta_ref|_sum = "
                  f"{np.sum(np.abs(delta_ref)):.2f} Å (= initial CV scale)")

        base_system = self.psf.createSystem(
            self.params,
            nonbondedMethod=omm_app.NoCutoff,
            nonbondedCutoff=NONBONDED_CUTOFF,
            constraints=omm_app.HBonds,
        )
        self.base_system_xml = openmm.XmlSerializer.serialize(base_system)

        if verbose:
            print("[ras-mcv-env] one-time energy minimization...")
        integrator = openmm.LangevinIntegrator(T_KELVIN * unit.kelvin, FRIC, STEPSIZE)
        sim = omm_app.Simulation(self.psf.topology,
                                  openmm.XmlSerializer.deserialize(self.base_system_xml),
                                  integrator, platform=self.platform)
        sim.context.setPositions(self.pdb.getPositions())
        sim.minimizeEnergy(maxIterations=200)
        st = sim.context.getState(getPositions=True, getVelocities=True)
        self._cached_init_positions = st.getPositions(asNumpy=True)
        pos_A = np.asarray(st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)) * 10.0
        cv0, d0 = _collective_cv(pos_A, self.pairs, self.targets, self.weights)
        self._cached_init_cv = cv0
        if verbose:
            print(f"[ras-mcv-env] initial collective CV = {cv0:.2f} Å")
            for i in range(n):
                print(f"    pair {self.pairs[i].tolist()}: start_now={d0[i]:6.2f}  "
                      f"start_ref={self.starts_ref[i]:6.2f}  target={self.targets[i]:6.2f}  "
                      f"w={int(self.weights[i]):+d}")
        del sim, integrator

        self.current_positions  = None
        self.current_velocities = None
        self.current_cv         = self._cached_init_cv
        self.biases             = []  # (amp, sigma, center) on collective CV
        self.last_action_norm   = np.zeros(ACTION_DIM, dtype=np.float32)
        self.action_count       = 0
        self.done               = False

    def _build_system_with_biases(self):
        """Add Gaussian biases on the collective CV via a single CustomCVForce
        wrapping 15 inner CustomBondForces (one per Fisher pair).

        Inner cv_i = distance_i (Å). Outer collective CV expression is built
        as a SymPy-like CustomCVForce summing wᵢ * (cv_i - target_i).
        """
        system = openmm.XmlSerializer.deserialize(self.base_system_xml)
        n = len(self.pairs)
        # Precompute the constant target-offset: Σᵢ wᵢ · targetᵢ
        target_const = float(np.sum(self.weights * self.targets))

        def build_sum_expr():
            """Return e.g. '-1.000000*cv0 + 1.000000*cv1 - 1.000000*cv2 ...'  (parseable)"""
            tokens = []
            for i in range(n):
                w = float(self.weights[i])
                aw = abs(w)
                if i == 0:
                    if w < 0:
                        tokens.append(f"-{aw:.6f}*cv{i}")
                    else:
                        tokens.append(f"{aw:.6f}*cv{i}")
                else:
                    op = "+" if w >= 0 else "-"
                    tokens.append(f"{op} {aw:.6f}*cv{i}")
            return " ".join(tokens)

        sum_str = build_sum_expr()
        const_op = "-" if target_const >= 0 else "+"
        collective_expr = f"({sum_str}) {const_op} {abs(target_const):.6f}"

        for (amp, sig, ctr) in self.biases:
            uid = uuid.uuid4().hex[:8]
            A, mu, sg = f"A_{uid}", f"mu_{uid}", f"sg_{uid}"
            energy_expr = f"{A}*exp(-(({collective_expr}-{mu})^2)/(2*{sg}^2))"
            cvforce = openmm.CustomCVForce(energy_expr)
            cvforce.addGlobalParameter(A,  amp)
            cvforce.addGlobalParameter(mu, ctr)             # in Å — collective CV is in Å
            cvforce.addGlobalParameter(sg, max(1e-6, sig))  # in Å
            for i in range(n):
                f_i = openmm.CustomBondForce("10.0*r")       # nm -> Å
                f_i.addBond(int(self.pairs[i, 0]), int(self.pairs[i, 1]), [])
                cvforce.addCollectiveVariable(f"cv{i}", f_i)
            system.addForce(cvforce)
        return system

    def _action_to_bias(self, a_norm):
        a = np.clip(np.asarray(a_norm, dtype=float), -1.0, 1.0)
        u = 0.5 * (a + 1.0)
        amp    = ACTION_LOW[0] + u[0] * (ACTION_HIGH[0] - ACTION_LOW[0])
        sigma  = ACTION_LOW[1] + u[1] * (ACTION_HIGH[1] - ACTION_LOW[1])
        offset = ACTION_LOW[2] + u[2] * (ACTION_HIGH[2] - ACTION_LOW[2])
        # offset > 0 → bias center placed BEHIND particle (at LARGER CV) → push DOWN
        center = self.current_cv + offset
        return float(amp), float(sigma), float(center)

    def reset(self):
        self.current_positions  = self._cached_init_positions
        self.current_velocities = None
        self.current_cv         = self._cached_init_cv
        self.biases = []
        self.last_action_norm = np.zeros(ACTION_DIM, dtype=np.float32)
        self.action_count = 0
        self.done = False
        return self.observe()

    def observe(self):
        cv = self.current_cv
        cv_norm = (cv - TARGET_CV_A) / max(self._cached_init_cv - TARGET_CV_A, 1e-6)
        return np.array([
            cv_norm, cv_norm,
            self.last_action_norm[0], self.last_action_norm[1], self.last_action_norm[2],
            self.action_count / MAX_ACTIONS_PER_EPISODE,
        ], dtype=np.float32)

    @property
    def current_cv1(self):
        return self.current_cv

    def distance_to_target(self):
        return abs(self.current_cv - TARGET_CV_A)

    def step(self, action_norm):
        a = np.clip(np.asarray(action_norm, dtype=float), -1.0, 1.0).astype(np.float32)
        amp, sigma, center = self._action_to_bias(a)
        self.biases.append((amp, sigma, center))

        cv_before = self.current_cv

        system = self._build_system_with_biases()
        integrator = openmm.LangevinIntegrator(T_KELVIN * unit.kelvin, FRIC, STEPSIZE)
        sim = omm_app.Simulation(self.psf.topology, system, integrator, platform=self.platform)
        sim.context.setPositions(self.current_positions)
        if self.current_velocities is not None:
            sim.context.setVelocities(self.current_velocities)
        else:
            sim.context.setVelocitiesToTemperature(T_KELVIN * unit.kelvin)

        cv_traj = []
        n_blocks = max(1, PROPAGATION_STEPS // DCDFREQ)
        for _ in range(n_blocks):
            integrator.step(DCDFREQ)
            st = sim.context.getState(getPositions=True)
            pos_A = np.asarray(st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)) * 10.0
            cv, _ = _collective_cv(pos_A, self.pairs, self.targets, self.weights)
            cv_traj.append(cv)
        fs = sim.context.getState(getPositions=True, getVelocities=True)
        self.current_positions  = fs.getPositions(asNumpy=True)
        self.current_velocities = fs.getVelocities(asNumpy=True)
        self.current_cv = float(cv_traj[-1]) if cv_traj else cv_before
        cv_traj = np.asarray(cv_traj, dtype=float)

        progress  = (cv_before - self.current_cv) * 1.0  # scale 1 since CV scale is ~30
        bias_cost = -0.01 * amp
        step_pen  = -0.2
        reached   = self.current_cv <= TARGET_CV_A + TARGET_RADIUS_A
        target_bonus = 100.0 if reached else 0.0
        shaping   = max(0.0, 5.0 - (self.current_cv - TARGET_CV_A))
        reward = float(progress + bias_cost + step_pen + shaping + target_bonus)

        self.action_count += 1
        self.last_action_norm = a
        self.done = bool(reached) or self.action_count >= MAX_ACTIONS_PER_EPISODE

        del sim, integrator
        info = {
            "cv1_before": cv_before, "cv1_after": self.current_cv,
            "cv_traj": cv_traj.tolist(),
            "amp": amp, "sigma": sigma, "center": center,
            "reached": reached, "n_biases": len(self.biases),
        }
        return self.observe(), reward, self.done, info

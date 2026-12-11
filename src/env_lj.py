"""
LJ13 RL environment — second test system for the Transformer + BC + DAgger
architecture. Wraps Edina's lj_common.py.

13 LJ particles in 3D vacuum, reduced units (σ=1nm, ε=1kJ/mol, m=1amu, T=24K).
The state space is the Kabsch-aligned Cartesian RMSD from current positions
to basin B (the higher-energy minimum we want to drive INTO). System starts
at basin A and we deposit Gaussian bias on the RMSD coordinate to push toward B.

Same external API as env_protein.py and analytical env.py — `reset` / `step` /
`observe` with continuous 3-D action.

Action (continuous in [-1, 1]^3):
    a[0]: amp_kj   in   [0.2, 2.0]   (LJ kT = 0.2 kJ/mol; amp scales kT-relative)
    a[1]: sigma_nm in   [0.05, 0.30]
    a[2]: offset_nm in  [-0.5, +0.5]

State (6-D):
    [rmsd_now_norm, dist_from_target_norm,
     prev_amp_norm, prev_sigma_norm, prev_offset_norm, n_actions_norm]

Hand policy (used as BC demo / DAgger expert):
    Place Gaussian AT (current_rmsd + |offset|) — i.e. BEHIND the particle on
    the RMSD axis = at LARGER RMSD. The repulsive Gaussian then pushes the
    particle to SMALLER RMSD = toward basin B.
"""
import os
import time
import numpy as np
import openmm as mm
import openmm.unit as unit

from lj_common import (
    create_lj_system, make_context, make_rmsd_force_to_reference,
    rmsd_to_reference, get_or_make_basins,
    TEMP_K, DT_PS, FRICTION_PER_PS, N_PARTICLES, BASIN_CACHE,
)


# ---- task setup ----
START_RMSD_NM   = None    # discovered at __init__ from basin A
TARGET_RMSD_NM  = 0.15    # success if RMSD-to-B < this
MAX_ACTIONS_PER_EPISODE = 30
PROPAGATION_STEPS = 3000  # 15 ps per action chunk at dt=0.005 ps
LOG_FRAME_INTERVAL = 30   # sample (rmsd, Rg, V) every N MD steps for the pathway audit

# Action bounds
STATE_DIM  = 6
ACTION_DIM = 3
ACTION_LOW  = np.array([0.3,  0.20, -0.8], dtype=np.float32)
ACTION_HIGH = np.array([1.5,  0.50,  0.8], dtype=np.float32)   # DHAM-baseline amp ceiling


def _make_platform():
    names = [mm.Platform.getPlatform(i).getName()
             for i in range(mm.Platform.getNumPlatforms())]
    for p in ("CUDA", "OpenCL", "CPU"):
        if p in names:
            return mm.Platform.getPlatformByName(p), p
    raise RuntimeError(f"No usable OpenMM platform; available={names}")


class LJ13Env:
    def __init__(self, rng=None, verbose=True, max_gaussians=None):
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.verbose = verbose

        # ---- discover or load basins ----
        if verbose:
            print(f"[lj-env] loading basins from {BASIN_CACHE} (or discovering)...")
        A, B = get_or_make_basins(cache_path=BASIN_CACHE, seed=0)
        self.pos_A = np.asarray(A[1], dtype=float)
        self.pos_B = np.asarray(B[1], dtype=float)
        self.E_A   = float(A[2])
        self.E_B   = float(B[2])
        if verbose:
            print(f"[lj-env]   E_A={self.E_A:+.3f}  E_B={self.E_B:+.3f}  kJ/mol")
            print(f"[lj-env]   cart RMSD(A,B) = {rmsd_to_reference(self.pos_A, self.pos_B):.3f} nm")

        # ---- system + reusable bias force ----
        self.max_gaussians = max_gaussians or MAX_ACTIONS_PER_EPISODE
        self._build_system()

        # ---- one-time energy minimization from basin A starting positions ----
        # We re-minimize each reset (it's cheap on 13 particles).
        st = self._get_state_from_positions(self.pos_A * unit.nanometer, minimize=True)
        self._cached_init_positions = st["positions"]
        self._cached_init_rmsd      = st["rmsd_to_B"]
        if verbose:
            print(f"[lj-env]   start RMSD-to-B (post-minimize) = {self._cached_init_rmsd:.3f} nm")

        # ---- per-episode state ----
        self.current_positions  = None
        self.current_velocities = None
        self.current_rmsd       = self._cached_init_rmsd
        self.action_count       = 0
        self.last_action_norm   = np.zeros(ACTION_DIM, dtype=np.float32)
        self.done               = False
        self.biases             = []   # list of (amp_kj, sigma_nm, center_nm)

        global START_RMSD_NM
        START_RMSD_NM = self._cached_init_rmsd

    def _build_system(self):
        """Build the OpenMM system with N_PARTICLES + max_gaussians of bias slots."""
        self.system = create_lj_system()
        # Add the bias force with empty Gaussians (amp=0)
        force = mm.CustomCVForce('0')
        terms = []
        for k in range(self.max_gaussians):
            force.addGlobalParameter(f'A_{k}',   0.0)
            force.addGlobalParameter(f'mu_{k}',  0.0)
            force.addGlobalParameter(f'sig_{k}', 1.0)
            terms.append(f'A_{k} * exp(-0.5 * ((r - mu_{k})^2 / (sig_{k}^2)))')
        force.setEnergyFunction(' + '.join(terms) if terms else '0')
        rmsd_force = make_rmsd_force_to_reference(self.pos_B)
        force.addCollectiveVariable('r', rmsd_force)
        self.system.addForce(force)

        # Build the OpenMM context (persists across episodes)
        self.context, self.integrator, self.platform_name = make_context(
            self.system, seed=int(self.rng.integers(1, 2**31 - 1))
        )
        if self.verbose:
            print(f"[lj-env]   OpenMM platform: {self.platform_name}")

    def _push_hills_to_context(self):
        """Push the current `self.biases` into the context's global parameters."""
        for k in range(self.max_gaussians):
            if k < len(self.biases):
                A, sig, mu = self.biases[k]
                self.context.setParameter(f'A_{k}',   float(A))
                self.context.setParameter(f'mu_{k}',  float(mu))
                self.context.setParameter(f'sig_{k}', max(float(sig), 1e-6))
            else:
                self.context.setParameter(f'A_{k}',   0.0)
                self.context.setParameter(f'mu_{k}',  0.0)
                self.context.setParameter(f'sig_{k}', 1.0)

    def _get_state_from_positions(self, pos_qty, minimize=False):
        """Set context positions, optionally minimize, return state info."""
        self.context.setPositions(pos_qty)
        if minimize:
            mm.LocalEnergyMinimizer.minimize(self.context, maxIterations=5000)
        st = self.context.getState(getPositions=True, getVelocities=True)
        pos_nm = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        rmsd = rmsd_to_reference(pos_nm, self.pos_B)
        return {
            "positions": st.getPositions(asNumpy=True),
            "velocities": st.getVelocities(asNumpy=True),
            "rmsd_to_B": float(rmsd),
        }

    def reset(self):
        # Restart from minimized basin-A positions, fresh velocities
        self.context.setPositions(self._cached_init_positions)
        self.context.setVelocitiesToTemperature(TEMP_K * unit.kelvin,
                                                  int(self.rng.integers(1, 2**31 - 1)))
        self.current_positions  = self._cached_init_positions
        self.current_velocities = None
        self.current_rmsd       = self._cached_init_rmsd
        self.biases             = []
        self.last_action_norm   = np.zeros(ACTION_DIM, dtype=np.float32)
        self.action_count       = 0
        self.done               = False
        # Per-MD-frame log for pathway audit
        self.frame_rmsd = []     # rmsd-to-B at each logged frame
        self.frame_Rg   = []     # radius of gyration (orthogonal feature)
        self.frame_V    = []     # total applied Gaussian bias V(s) at that frame's s = rmsd
        self._push_hills_to_context()
        return self.observe()

    def observe(self):
        rmsd_now = self.current_rmsd
        # Normalize: 0 = at target, 1 = at start
        span = max(self._cached_init_rmsd - TARGET_RMSD_NM, 1e-6)
        rmsd_norm = (rmsd_now - TARGET_RMSD_NM) / span
        dist_norm = (rmsd_now - TARGET_RMSD_NM) / span  # same here, redundant slot
        return np.array([
            rmsd_norm,
            dist_norm,
            self.last_action_norm[0],
            self.last_action_norm[1],
            self.last_action_norm[2],
            self.action_count / MAX_ACTIONS_PER_EPISODE,
        ], dtype=np.float32)

    def distance_to_target(self):
        return abs(self.current_rmsd - TARGET_RMSD_NM)

    def _action_to_bias(self, a_norm):
        a = np.clip(np.asarray(a_norm, dtype=float), -1.0, 1.0)
        u = 0.5 * (a + 1.0)
        amp    = ACTION_LOW[0] + u[0] * (ACTION_HIGH[0] - ACTION_LOW[0])
        sigma  = ACTION_LOW[1] + u[1] * (ACTION_HIGH[1] - ACTION_LOW[1])
        offset = ACTION_LOW[2] + u[2] * (ACTION_HIGH[2] - ACTION_LOW[2])
        center = self.current_rmsd + offset
        return float(amp), float(sigma), float(center)

    def step(self, action_norm):
        a = np.clip(np.asarray(action_norm, dtype=float), -1.0, 1.0).astype(np.float32)
        amp, sigma, center = self._action_to_bias(a)
        self.biases.append((amp, sigma, center))
        self._push_hills_to_context()

        rmsd_before = self.current_rmsd

        # Propagate with per-frame logging for the pathway-distortion audit
        n_chunks = max(1, PROPAGATION_STEPS // LOG_FRAME_INTERVAL)
        for _ in range(n_chunks):
            self.integrator.step(LOG_FRAME_INTERVAL)
            st_log = self.context.getState(getPositions=True)
            pos_log_nm = st_log.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
            rmsd_now = float(rmsd_to_reference(pos_log_nm, self.pos_B))
            # Radius of gyration as the orthogonal feature
            com = pos_log_nm.mean(axis=0)
            Rg  = float(np.sqrt(((pos_log_nm - com) ** 2).sum(axis=1).mean()))
            # Total applied bias V(s) at the current bias-CV value
            V_now = 0.0
            for (A, sg, mu) in self.biases:
                V_now += A * np.exp(-0.5 * ((rmsd_now - mu) / max(sg, 1e-6)) ** 2)
            self.frame_rmsd.append(rmsd_now)
            self.frame_Rg.append(Rg)
            self.frame_V.append(float(V_now))
        st = self.context.getState(getPositions=True, getVelocities=True)
        pos_nm = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        self.current_positions  = st.getPositions(asNumpy=True)
        self.current_velocities = st.getVelocities(asNumpy=True)
        self.current_rmsd = float(rmsd_to_reference(pos_nm, self.pos_B))

        # Reward (loose — for diagnostics only)
        progress = (rmsd_before - self.current_rmsd) * 10.0     # >0 if moved TOWARD B
        bias_cost = -0.05 * amp
        step_pen = -0.2
        reached = self.current_rmsd < TARGET_RMSD_NM
        target_bonus = 100.0 if reached else 0.0
        shaping = max(0.0, 2.0 * (0.5 - self.current_rmsd))
        reward = float(progress + bias_cost + step_pen + shaping + target_bonus)

        self.action_count += 1
        self.last_action_norm = a
        self.done = bool(reached) or self.action_count >= MAX_ACTIONS_PER_EPISODE

        info = {
            "rmsd_before": rmsd_before,
            "rmsd_after":  self.current_rmsd,
            "amp": amp, "sigma": sigma, "center": center,
            "reached": reached,
            "n_biases": len(self.biases),
            # also store the cv attribute names env_protein uses (for compat with trainers)
            "cv1_before": rmsd_before,
            "cv1_after":  self.current_rmsd,
        }
        return self.observe(), reward, self.done, info

    @property
    def current_cv1(self):
        """Alias for compatibility with protein trainer (which logs `final_cv1`)."""
        return self.current_rmsd

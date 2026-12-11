"""Two-feature protein environment for Mg-phosphate unbinding.

This module is based on the supervisor-confirmed protein 1D environment and
Ras multi-CV template. It keeps the action/state dimensions checkpoint-compatible
while replacing the scalar progress coordinate with a two-feature composite CV.
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path

from types import SimpleNamespace

import numpy as np
import openmm
import openmm.app as omm_app
import openmm.unit as unit


# Molecular inputs. Local layout: the PSF/PDB/toppar.str live next to this
# module in src/ (repointed from the original cluster path). Override with the
# PROTEIN2F_INPUT_ROOT env var if you keep them elsewhere. NOTE: toppar.str
# references a sibling toppar/ directory of CHARMM .prm/.rtf/.str files that
# must also be present in INPUT_ROOT for createSystem() to succeed.
INPUT_ROOT = Path(os.environ.get("PROTEIN2F_INPUT_ROOT",
                                 Path(__file__).resolve().parent))
PSF_FILE = str(INPUT_ROOT / "step3_input.psf")
PDB_FILE = str(INPUT_ROOT / "traj_0.restart.pdb")
TOPPAR = str(INPUT_ROOT / "toppar.str")

# CV1: Mg-phosphate P.
CV1_MG_INDEX = 7799
CV1_P_INDEX = 7840

# CV2: audited PROB:ARG789 NH1 to PROA:GLU63 OE2.
CV2_ARG_INDEX = 3806
CV2_GLU_INDEX = 960

START_CV1_A = 3.3213197678031543
START_CV2_A = 9.409952
TARGET_CV1_A = 12.0
TARGET_CV2_A = 7.5
TARGET_CV1_RADIUS_A = 0.60

MAX_ACTIONS_PER_EPISODE = 80
PROPAGATION_STEPS = 5000
DCDFREQ = 40
STEPSIZE = 0.002 * unit.picoseconds
T_KELVIN = 300.0
FRIC = 1.0 / unit.picoseconds
NONBONDED_CUTOFF = 1.0 * unit.nanometer
SWITCH_DISTANCE = 0.9 * unit.nanometer     # LJ switching for PME
BOX_EDGE_NM = 10.1                          # 101 A cube (see env_protein.py note)
BACKBONE_K = 100.0
LOOP_RESIDUES_TO_FREE = list(range(12, 21)) + list(range(33, 38)) + list(range(60, 66))

STATE_DIM = 6
ACTION_DIM = 3
ACTION_LOW = np.array([1.0, 0.3, -1.5], dtype=np.float32)
ACTION_HIGH = np.array([6.0, 1.0, 1.5], dtype=np.float32)

PROFILE_TEMPLATE_LINEAR = "template_linear"
PROFILE_THRESHOLD_CLIPPED = "threshold_clipped"
SUPPORTED_PROFILES = (PROFILE_TEMPLATE_LINEAR, PROFILE_THRESHOLD_CLIPPED)


@dataclass(frozen=True)
class CompositeDefinition:
    profile: str
    w1: float
    w2: float
    target_cv1_A: float
    target_cv2_A: float
    start_cv1_A: float
    start_cv2_A: float


def template_weight(start_A: float, target_A: float) -> float:
    delta = float(target_A) - float(start_A)
    if abs(delta) < 1e-12:
        return 0.0
    return -float(np.sign(delta))


def composite_definition(profile: str = PROFILE_TEMPLATE_LINEAR) -> CompositeDefinition:
    if profile not in SUPPORTED_PROFILES:
        raise ValueError(f"Unsupported composite profile {profile!r}; expected one of {SUPPORTED_PROFILES}")
    return CompositeDefinition(
        profile=profile,
        w1=template_weight(START_CV1_A, TARGET_CV1_A),
        w2=template_weight(START_CV2_A, TARGET_CV2_A),
        target_cv1_A=TARGET_CV1_A,
        target_cv2_A=TARGET_CV2_A,
        start_cv1_A=START_CV1_A,
        start_cv2_A=START_CV2_A,
    )


def composite_cv(cv1_A: float, cv2_A: float, profile: str = PROFILE_TEMPLATE_LINEAR) -> float:
    definition = composite_definition(profile)
    cv1 = float(cv1_A)
    cv2 = float(cv2_A)
    if profile == PROFILE_TEMPLATE_LINEAR:
        return float(
            definition.w1 * (cv1 - definition.target_cv1_A)
            + definition.w2 * (cv2 - definition.target_cv2_A)
        )
    if profile == PROFILE_THRESHOLD_CLIPPED:
        return float(max(0.0, definition.target_cv1_A - cv1) + max(0.0, definition.target_cv2_A - cv2))
    raise ValueError(profile)


def success_predicate(cv1_A: float, cv2_A: float) -> bool:
    return bool(float(cv1_A) >= TARGET_CV1_A and float(cv2_A) >= TARGET_CV2_A)


def direction_check(profile: str = PROFILE_TEMPLATE_LINEAR, eps_A: float = 0.1) -> dict[str, float | bool | str]:
    base = composite_cv(START_CV1_A, START_CV2_A, profile)
    cv1_forward = composite_cv(START_CV1_A + eps_A, START_CV2_A, profile)
    # Template-linear encodes CV2 target direction from start->target, which is
    # decreasing here because the start is already above 7.5 A.
    cv2_template_forward = composite_cv(START_CV1_A, START_CV2_A - eps_A, profile)
    return {
        "profile": profile,
        "base_composite": base,
        "cv1_plus_eps_composite": cv1_forward,
        "cv2_template_direction_composite": cv2_template_forward,
        "cv1_moves_toward_target": cv1_forward < base,
        "cv2_template_direction_moves_toward_target": cv2_template_forward < base,
        "success_gate_start": success_predicate(START_CV1_A, START_CV2_A),
        "success_gate_target": success_predicate(TARGET_CV1_A, TARGET_CV2_A),
    }


def _read_params(filename: str):
    par_files = []
    with open(filename, encoding="utf-8") as f:
        for line in f:
            s = line.split("!")[0].strip()
            if s:
                par_files.append(s)
    here = os.path.dirname(os.path.abspath(filename))
    par_files = [p if os.path.isabs(p) else os.path.join(here, p) for p in par_files]
    return omm_app.CharmmParameterSet(*par_files)


def _add_backbone_posres(system, psf, pdb, k_kcal_per_mol_nm2, skip_indices):
    skip = set(skip_indices)
    k_kj = k_kcal_per_mol_nm2 * 4.184
    force = openmm.CustomExternalForce("k*((x-x0)^2 + (y-y0)^2 + (z-z0)^2)")
    force.addGlobalParameter("k", k_kj)
    for name in ("x0", "y0", "z0"):
        force.addPerParticleParameter(name)
    n_added = 0
    for i, pos in enumerate(pdb.positions):
        if i in skip:
            continue
        atom = psf.atom_list[i]
        if atom.name in ("N", "CA", "C"):
            xyz = pos.value_in_unit(unit.nanometer)
            force.addParticle(i, xyz)
            n_added += 1
    system.addForce(force)
    return force, n_added


def _resolve_loop_atom_indices(psf, segid_filter="PROA"):
    out = set()
    target = set(LOOP_RESIDUES_TO_FREE)
    for i, atom in enumerate(psf.atom_list):
        residue = getattr(atom, "residue", None)
        if residue is None:
            continue
        if segid_filter and getattr(residue, "system", None) != segid_filter:
            continue
        if residue.idx in target and atom.name in ("N", "CA", "C"):
            out.add(i)
    return out


def _make_platform(prefer: tuple[str, ...] = ("CUDA", "OpenCL", "CPU")):
    names = [openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())]
    for name in prefer:
        if name in names:
            return openmm.Platform.getPlatformByName(name), name
    raise RuntimeError(f"No usable OpenMM platform; available={names}")


def _compute_cv_from_positions_A(pos_A: np.ndarray) -> tuple[float, float, float]:
    cv1 = float(np.linalg.norm(pos_A[CV1_MG_INDEX] - pos_A[CV1_P_INDEX]))
    cv2 = float(np.linalg.norm(pos_A[CV2_ARG_INDEX] - pos_A[CV2_GLU_INDEX]))
    return cv1, cv2, composite_cv(cv1, cv2)


def _propagate(simulation, steps, dcdfreq, profile):
    rows = []
    n_blocks = max(1, int(steps) // int(dcdfreq))
    for block in range(n_blocks):
        simulation.integrator.step(dcdfreq)
        state = simulation.context.getState(getPositions=True, getVelocities=True, getEnergy=True)
        pos_nm = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        pos_A = np.asarray(pos_nm, dtype=float) * 10.0
        cv1 = float(np.linalg.norm(pos_A[CV1_MG_INDEX] - pos_A[CV1_P_INDEX]))
        cv2 = float(np.linalg.norm(pos_A[CV2_ARG_INDEX] - pos_A[CV2_GLU_INDEX]))
        comp = composite_cv(cv1, cv2, profile)
        rows.append(
            {
                "block": block,
                "cv1_A": cv1,
                "cv2_A": cv2,
                "composite_cv": comp,
                "potential_energy_kj_mol": float(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)),
            }
        )
    final_state = simulation.context.getState(getPositions=True, getVelocities=True)
    return rows, final_state.getPositions(asNumpy=True), final_state.getVelocities(asNumpy=True)


class ProteinTwoFeatureEnv:
    """Checkpoint-compatible 6D-state protein environment with two-feature bias."""

    def __init__(
        self,
        rng=None,
        verbose=True,
        composite_profile: str = PROFILE_TEMPLATE_LINEAR,
        propagation_steps: int = PROPAGATION_STEPS,
        dcdfreq: int = DCDFREQ,
        platform_preference: tuple[str, ...] = ("CUDA", "OpenCL", "CPU"),
        minimize: bool = True,
    ):
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.verbose = verbose
        self.composite_profile = composite_profile
        self.propagation_steps = int(propagation_steps)
        self.dcdfreq = int(dcdfreq)
        self.platform, self.platform_name = _make_platform(platform_preference)
        self.psf = omm_app.CharmmPsfFile(PSF_FILE)
        self.pdb = omm_app.PDBFile(PDB_FILE)
        self.params = _read_params(TOPPAR)

        # Tier-0 physics fix (see env_protein.py for the full rationale):
        #  - explicit periodic box (shipped CRYST1 is zeroed)
        #  - shift the origin-centered restart into the primary cell so the
        #    absolute-coordinate backbone restraints don't blow up under PBC
        #  - PME + LJ switching instead of CutoffNonPeriodic (no long-range/PBC)
        #  - HBonds constraints so dt = 2 fs is stable
        self.psf.setBox(BOX_EDGE_NM * unit.nanometer,
                        BOX_EDGE_NM * unit.nanometer,
                        BOX_EDGE_NM * unit.nanometer)
        _raw = np.asarray(self.pdb.getPositions().value_in_unit(unit.nanometer))
        _shift = BOX_EDGE_NM / 2.0 - _raw.mean(axis=0)
        self._init_positions = unit.Quantity(_raw + _shift, unit.nanometer)

        base_system = self.psf.createSystem(
            self.params,
            nonbondedMethod=omm_app.PME,
            nonbondedCutoff=NONBONDED_CUTOFF,
            switchDistance=SWITCH_DISTANCE,
            constraints=omm_app.HBonds,
        )
        loop_skip = _resolve_loop_atom_indices(self.psf)
        skip_indices = loop_skip | {CV1_MG_INDEX, CV1_P_INDEX, CV2_ARG_INDEX, CV2_GLU_INDEX}
        _, n_added = _add_backbone_posres(
            base_system, self.psf, SimpleNamespace(positions=self._init_positions),
            BACKBONE_K, skip_indices)
        self.base_system_xml = openmm.XmlSerializer.serialize(base_system)
        if self.verbose:
            print(f"[env2f] platform={self.platform_name} backbone_restraints={n_added}")

        integrator = openmm.LangevinIntegrator(T_KELVIN * unit.kelvin, FRIC, STEPSIZE)
        sim = omm_app.Simulation(
            self.psf.topology,
            openmm.XmlSerializer.deserialize(self.base_system_xml),
            integrator,
            platform=self.platform,
        )
        sim.context.setPositions(self._init_positions)
        if minimize:
            sim.minimizeEnergy(maxIterations=100)
        st = sim.context.getState(getPositions=True, getVelocities=True)
        self._cached_init_positions = st.getPositions(asNumpy=True)
        pos_A = np.asarray(self._cached_init_positions.value_in_unit(unit.nanometer)) * 10.0
        self._cached_init_cv1, self._cached_init_cv2, self._cached_init_composite = _compute_cv_from_positions_A(pos_A)
        del sim, integrator
        self.reset()

    def _build_system_with_biases(self):
        system = openmm.XmlSerializer.deserialize(self.base_system_xml)
        for bias in self.biases:
            amp = float(bias["amp"])
            sigma = float(bias["sigma"])
            center = float(bias["center"])
            uid = uuid.uuid4().hex[:8]
            if self.composite_profile == PROFILE_TEMPLATE_LINEAR:
                definition = composite_definition(self.composite_profile)
                comp_expr = f"(w1_{uid}*(cv1-t1_{uid}) + w2_{uid}*(cv2-t2_{uid}))"
            elif self.composite_profile == PROFILE_THRESHOLD_CLIPPED:
                comp_expr = f"(max(0,t1_{uid}-cv1) + max(0,t2_{uid}-cv2))"
            else:
                raise ValueError(self.composite_profile)
            force = openmm.CustomCVForce(f"A_{uid}*exp(-(({comp_expr}-mu_{uid})^2)/(2*sg_{uid}^2))")
            force.addGlobalParameter(f"A_{uid}", amp * 4.184)
            force.addGlobalParameter(f"mu_{uid}", center)
            force.addGlobalParameter(f"sg_{uid}", max(1e-6, sigma))
            cv1_force = openmm.CustomBondForce("10.0*r")
            cv1_force.addBond(CV1_MG_INDEX, CV1_P_INDEX)
            cv2_force = openmm.CustomBondForce("10.0*r")
            cv2_force.addBond(CV2_ARG_INDEX, CV2_GLU_INDEX)
            force.addCollectiveVariable("cv1", cv1_force)
            force.addCollectiveVariable("cv2", cv2_force)
            if self.composite_profile == PROFILE_TEMPLATE_LINEAR:
                force.addGlobalParameter(f"w1_{uid}", definition.w1)
                force.addGlobalParameter(f"w2_{uid}", definition.w2)
                force.addGlobalParameter(f"t1_{uid}", definition.target_cv1_A)
                force.addGlobalParameter(f"t2_{uid}", definition.target_cv2_A)
            elif self.composite_profile == PROFILE_THRESHOLD_CLIPPED:
                force.addGlobalParameter(f"t1_{uid}", TARGET_CV1_A)
                force.addGlobalParameter(f"t2_{uid}", TARGET_CV2_A)
            system.addForce(force)
        return system

    def _action_to_bias(self, action_norm):
        a = np.clip(np.asarray(action_norm, dtype=float), -1.0, 1.0)
        u = 0.5 * (a + 1.0)
        amp = ACTION_LOW[0] + u[0] * (ACTION_HIGH[0] - ACTION_LOW[0])
        sigma = ACTION_LOW[1] + u[1] * (ACTION_HIGH[1] - ACTION_LOW[1])
        offset = ACTION_LOW[2] + u[2] * (ACTION_HIGH[2] - ACTION_LOW[2])
        center = self.current_composite + offset
        return float(amp), float(sigma), float(center), float(offset)

    def reset(self):
        self.current_positions = self._cached_init_positions
        self.current_velocities = None
        self.current_cv1 = self._cached_init_cv1
        self.current_cv2 = self._cached_init_cv2
        self.current_composite = composite_cv(self.current_cv1, self.current_cv2, self.composite_profile)
        self.prev_composite = self.current_composite
        self.biases = []
        self.last_action_norm = np.zeros(ACTION_DIM, dtype=np.float32)
        self.action_count = 0
        self.done = False
        return self.observe()

    def observe(self):
        start_comp = composite_cv(START_CV1_A, START_CV2_A, self.composite_profile)
        target_comp = composite_cv(TARGET_CV1_A, TARGET_CV2_A, self.composite_profile)
        denom = max(1e-6, abs(start_comp - target_comp))
        progress_norm = (start_comp - self.current_composite) / denom
        dist_norm = (self.current_composite - target_comp) / denom
        return np.array(
            [
                progress_norm,
                dist_norm,
                self.last_action_norm[0],
                self.last_action_norm[1],
                self.last_action_norm[2],
                self.action_count / MAX_ACTIONS_PER_EPISODE,
            ],
            dtype=np.float32,
        )

    def distance_to_target(self):
        return abs(composite_cv(TARGET_CV1_A, TARGET_CV2_A, self.composite_profile) - self.current_composite)

    def step(self, action_norm):
        action = np.clip(np.asarray(action_norm, dtype=float), -1.0, 1.0).astype(np.float32)
        amp, sigma, center, offset = self._action_to_bias(action)
        self.biases.append({"amp": amp, "sigma": sigma, "center": center, "offset": offset})
        before_cv1 = self.current_cv1
        before_cv2 = self.current_cv2
        before_comp = self.current_composite

        system = self._build_system_with_biases()
        integrator = openmm.LangevinIntegrator(T_KELVIN * unit.kelvin, FRIC, STEPSIZE)
        sim = omm_app.Simulation(self.psf.topology, system, integrator, platform=self.platform)
        sim.context.setPositions(self.current_positions)
        if self.current_velocities is not None:
            sim.context.setVelocities(self.current_velocities)
        else:
            sim.context.setVelocitiesToTemperature(T_KELVIN * unit.kelvin)

        trace, final_pos, final_vel = _propagate(sim, self.propagation_steps, self.dcdfreq, self.composite_profile)
        self.current_positions = final_pos
        self.current_velocities = final_vel
        if trace:
            last = trace[-1]
            self.current_cv1 = float(last["cv1_A"])
            self.current_cv2 = float(last["cv2_A"])
            self.current_composite = float(last["composite_cv"])

        comp_progress = before_comp - self.current_composite
        cv1_progress = self.current_cv1 - before_cv1
        cv2_gate_ok = self.current_cv2 >= TARGET_CV2_A
        cv1_gate_ok = self.current_cv1 >= TARGET_CV1_A
        reached = success_predicate(self.current_cv1, self.current_cv2)
        bias_cost = -0.05 * amp
        step_penalty = -0.2
        target_bonus = 100.0 if reached else 0.0
        reward = float(10.0 * comp_progress + 1.0 * cv1_progress + bias_cost + step_penalty + target_bonus)

        self.action_count += 1
        self.last_action_norm = action
        self.done = bool(reached) or self.action_count >= MAX_ACTIONS_PER_EPISODE
        self.prev_composite = self.current_composite
        del sim, integrator

        info = {
            "cv1_before_A": before_cv1,
            "cv2_before_A": before_cv2,
            "composite_before": before_comp,
            "cv1_after_A": self.current_cv1,
            "cv2_after_A": self.current_cv2,
            "composite_after": self.current_composite,
            "target_cv1_hit": bool(cv1_gate_ok),
            "target_cv2_hit": bool(cv2_gate_ok),
            "reached": bool(reached),
            "amp": amp,
            "sigma": sigma,
            "center": center,
            "offset": offset,
            "reward_comp_progress": float(10.0 * comp_progress),
            "reward_cv1_progress": float(cv1_progress),
            "reward_bias_cost": bias_cost,
            "reward_step_penalty": step_penalty,
            "reward_target_bonus": target_bonus,
            "trace": trace,
            "n_biases": len(self.biases),
        }
        return self.observe(), reward, self.done, info

    def write_endpoint_pdb(self, path: str | os.PathLike[str]):
        with open(path, "w", encoding="utf-8") as f:
            omm_app.PDBFile.writeFile(self.psf.topology, self.current_positions, f)

    def dry_run_summary(self) -> dict[str, object]:
        return {
            "psf_file": PSF_FILE,
            "pdb_file": PDB_FILE,
            "toppar": TOPPAR,
            "platform": self.platform_name,
            "composite_profile": self.composite_profile,
            "cv1_atoms": [CV1_MG_INDEX, CV1_P_INDEX],
            "cv2_atoms": [CV2_ARG_INDEX, CV2_GLU_INDEX],
            "initial_cv1_A": self.current_cv1,
            "initial_cv2_A": self.current_cv2,
            "initial_composite": self.current_composite,
            "target_cv1_A": TARGET_CV1_A,
            "target_cv2_A": TARGET_CV2_A,
            "success_at_start": success_predicate(self.current_cv1, self.current_cv2),
            "direction_check": direction_check(self.composite_profile),
        }


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=SUPPORTED_PROFILES, default=PROFILE_TEMPLATE_LINEAR)
    parser.add_argument("--out-json", default=None)
    parser.add_argument("--no-minimize", action="store_true")
    args = parser.parse_args()
    env = ProteinTwoFeatureEnv(composite_profile=args.profile, minimize=not args.no_minimize)
    summary = env.dry_run_summary()
    print(json.dumps(summary, indent=2))
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Protein Pi-unbinding environment v-multicv — 15-feature Fisher collective CV.

This is the protein analogue of ``env_ras_multicv.py`` (Task 2 / Fig 7). Instead
of biasing a single Mg-P distance (env_protein.py) or a 2-feature composite
(env_protein_two_feature.py), it drives a COLLECTIVE coordinate built from N
Fisher-discriminative heavy-atom pair distances that separate the bound
(Pi ~3 A) from the unbound (Pi >7 A) ensemble:

    CV = Σᵢ wᵢ · (dᵢ - targetᵢ),      wᵢ = -sign(targetᵢ - startᵢ)

With this sign convention the collective CV starts positive (≈ Σᵢ|Δᵢ|) and
reaches ≈0 when every Fisher distance has hit its unbound target. A policy-chosen
Gaussian is deposited on this scalar via a single ``CustomCVForce`` wrapping N
inner ``CustomBondForce("10.0*r")`` terms — identical machinery to the Ras
multi-CV env, retargeted onto the KRAS·GDP·Pi·Mg topology.

Fisher pairs/targets/starts are loaded from .npy files produced by
``select_protein_fisher_pairs.py``:
    md_protein_fisher_pairs.npy    (N, 2) int atom indices (0-based)
    md_protein_fisher_targets.npy  (N,)   unbound target distances (A)
    md_protein_fisher_starts.npy   (N,)   bound start distances (A)
in INPUT_ROOT (default: this src/ dir; override via PROTEIN_MCV_INPUT_ROOT).

State (6-D) / action (3-D) match the other protein envs so the existing
Transformer checkpoints stay shape-compatible.
"""
import os
import uuid
import numpy as np
import openmm
import openmm.unit as unit
import openmm.app as omm_app

# ---- inputs (local layout; same PSF/PDB/toppar as the other protein envs) ----
INPUT_ROOT = os.environ.get("PROTEIN_MCV_INPUT_ROOT", os.path.dirname(__file__))
PSF_FILE = os.path.join(INPUT_ROOT, "step3_input.psf")
PDB_FILE = os.path.join(INPUT_ROOT, "traj_0.restart.pdb")
TOPPAR   = os.path.join(INPUT_ROOT, "toppar.str")

PAIRS_NPY   = os.path.join(INPUT_ROOT, "md_protein_fisher_pairs.npy")
TARGETS_NPY = os.path.join(INPUT_ROOT, "md_protein_fisher_targets.npy")
STARTS_NPY  = os.path.join(INPUT_ROOT, "md_protein_fisher_starts.npy")

# CV atoms whose backbone restraint must be released (Mg + phosphate P are the
# canonical pair; the Fisher pair atoms are additionally freed at __init__).
ATOM1_INDEX = 7799   # Mg
ATOM2_INDEX = 7840   # P of HETC (H2PO4)

TARGET_CV_A     = 2.00     # collective CV ~0 when all Fisher distances hit target
TARGET_RADIUS_A = 1.50
MAX_ACTIONS_PER_EPISODE = 80

# MD config — matches env_protein.py / env_protein_two_feature.py
PROPAGATION_STEPS = 5000
DCDFREQ           = 40
STEPSIZE          = 0.002 * unit.picoseconds
T_KELVIN          = 300.0
FRIC              = 1.0 / unit.picoseconds
NONBONDED_CUTOFF  = 1.0 * unit.nanometer
BACKBONE_K        = 100.0
LOOP_RESIDUES_TO_FREE = list(range(12, 21)) + list(range(33, 38)) + list(range(60, 66))

STATE_DIM  = 6
ACTION_DIM = 3
# amp in kcal/mol (converted ×4.184 internally). The collective CV spans many
# Angstrom over N pairs, each feeling ~1/N of the bias force, so the amp ceiling
# is higher than the 1-D env — tune per Fisher-set scale (cf. Ras used up to 50 kJ).
ACTION_LOW  = np.array([2.0, 0.7, -3.0], dtype=np.float32)
ACTION_HIGH = np.array([12.0, 4.0, 8.0], dtype=np.float32)


def _read_params(filename):
    par_files = []
    with open(filename) as f:
        for line in f:
            s = line.split('!')[0].strip()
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


def _resolve_loop_atom_indices(psf, segid_filter="PROA"):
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
    forced = os.environ.get("OPENMM_PLATFORM")
    if forced and forced in names:
        return openmm.Platform.getPlatformByName(forced), forced
    for p in ("CUDA", "OpenCL", "CPU"):
        if p in names:
            return openmm.Platform.getPlatformByName(p), p
    raise RuntimeError(f"No usable OpenMM platform; available={names}")


def _collective_cv(positions_A, pairs, targets_A, weights):
    """CV = Σᵢ wᵢ · (dᵢ - targetᵢ). weights = -sign(target - start)."""
    d_now = np.linalg.norm(positions_A[pairs[:, 0]] - positions_A[pairs[:, 1]], axis=1)
    return float(np.sum(weights * (d_now - targets_A))), d_now


def _load_fisher_arrays():
    for path in (PAIRS_NPY, TARGETS_NPY, STARTS_NPY):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Fisher array not found: {path}\n"
                "Generate the Fisher pair set first with select_protein_fisher_pairs.py "
                "(it produces md_protein_fisher_{pairs,targets,starts}.npy).")
    pairs = np.load(PAIRS_NPY).astype(int)
    targets = np.load(TARGETS_NPY).astype(float)
    starts = np.load(STARTS_NPY).astype(float)
    if not (len(pairs) == len(targets) == len(starts)):
        raise ValueError("Fisher arrays length mismatch: "
                         f"pairs={len(pairs)} targets={len(targets)} starts={len(starts)}")
    return pairs, targets, starts


class ProteinMultiCVEnv:
    """Protein Pi-unbinding via an N-distance Fisher collective CV."""

    def __init__(self, rng=None, verbose=True, propagation_steps=PROPAGATION_STEPS,
                 dcdfreq=DCDFREQ, minimize=True):
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.verbose = verbose
        self.propagation_steps = int(propagation_steps)
        self.dcdfreq = int(dcdfreq)

        self.platform, self.platform_name = _make_platform()
        self.psf = omm_app.CharmmPsfFile(PSF_FILE)
        self.pdb = omm_app.PDBFile(PDB_FILE)
        self.params = _read_params(TOPPAR)

        self.pairs, self.targets, self.starts_ref = _load_fisher_arrays()
        n = len(self.pairs)
        delta_ref = self.targets - self.starts_ref
        self.weights = -np.sign(delta_ref).astype(float)  # initial CV > 0
        if verbose:
            print(f"[prot-mcv] platform={self.platform_name}  Fisher pairs={n}  "
                  f"|delta|_sum={np.sum(np.abs(delta_ref)):.2f} A (initial CV scale)")

        base_system = self.psf.createSystem(
            self.params,
            nonbondedMethod=omm_app.CutoffNonPeriodic,
            nonbondedCutoff=NONBONDED_CUTOFF,
            constraints=None,
        )
        loop_skip = _resolve_loop_atom_indices(self.psf)
        cv_atoms = set(int(i) for i in self.pairs.ravel()) | {ATOM1_INDEX, ATOM2_INDEX}
        skip_indices = loop_skip | cv_atoms
        _, n_added = _add_backbone_posres(base_system, self.psf, self.pdb,
                                          BACKBONE_K, skip_indices)
        self.base_system_xml = openmm.XmlSerializer.serialize(base_system)
        if verbose:
            print(f"[prot-mcv] backbone restraints={n_added} (loops freed={len(loop_skip)}, "
                  f"cv atoms freed={len(cv_atoms)})")

        integrator = openmm.LangevinIntegrator(T_KELVIN * unit.kelvin, FRIC, STEPSIZE)
        sim = omm_app.Simulation(self.psf.topology,
                                  openmm.XmlSerializer.deserialize(self.base_system_xml),
                                  integrator, platform=self.platform)
        sim.context.setPositions(self.pdb.getPositions())
        if minimize:
            sim.minimizeEnergy(maxIterations=100)
        st = sim.context.getState(getPositions=True, getVelocities=True)
        self._cached_init_positions = st.getPositions(asNumpy=True)
        pos_A = np.asarray(st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)) * 10.0
        cv0, d0 = _collective_cv(pos_A, self.pairs, self.targets, self.weights)
        self._cached_init_cv = cv0
        if verbose:
            print(f"[prot-mcv] initial collective CV = {cv0:.2f} A")
        del sim, integrator

        self.current_positions = None
        self.current_velocities = None
        self.current_cv = self._cached_init_cv
        self.biases = []
        self.last_action_norm = np.zeros(ACTION_DIM, dtype=np.float32)
        self.action_count = 0
        self.done = False

    def _build_system_with_biases(self):
        system = openmm.XmlSerializer.deserialize(self.base_system_xml)
        n = len(self.pairs)
        target_const = float(np.sum(self.weights * self.targets))

        def build_sum_expr():
            tokens = []
            for i in range(n):
                w = float(self.weights[i]); aw = abs(w)
                if i == 0:
                    tokens.append(f"{'-' if w < 0 else ''}{aw:.6f}*cv{i}")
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
            cvforce.addGlobalParameter(A,  amp * 4.184)   # kcal → kJ/mol
            cvforce.addGlobalParameter(mu, ctr)           # Å (collective CV in Å)
            cvforce.addGlobalParameter(sg, max(1e-6, sig))
            for i in range(n):
                f_i = openmm.CustomBondForce("10.0*r")     # nm → Å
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
        # offset > 0 → bias center BEHIND particle (larger CV) → push toward smaller CV (unbound)
        center = self.current_cv + offset
        return float(amp), float(sigma), float(center)

    def reset(self):
        self.current_positions = self._cached_init_positions
        self.current_velocities = None
        self.current_cv = self._cached_init_cv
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
        n_blocks = max(1, self.propagation_steps // self.dcdfreq)
        for _ in range(n_blocks):
            integrator.step(self.dcdfreq)
            st = sim.context.getState(getPositions=True)
            pos_A = np.asarray(st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)) * 10.0
            cv, _ = _collective_cv(pos_A, self.pairs, self.targets, self.weights)
            cv_traj.append(cv)
        fs = sim.context.getState(getPositions=True, getVelocities=True)
        self.current_positions = fs.getPositions(asNumpy=True)
        self.current_velocities = fs.getVelocities(asNumpy=True)
        self.current_cv = float(cv_traj[-1]) if cv_traj else cv_before
        cv_traj = np.asarray(cv_traj, dtype=float)

        progress  = (cv_before - self.current_cv) * 1.0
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

    def dry_run_summary(self):
        return {
            "psf_file": PSF_FILE, "pdb_file": PDB_FILE, "toppar": TOPPAR,
            "platform": self.platform_name,
            "n_fisher_pairs": int(len(self.pairs)),
            "initial_collective_cv_A": float(self._cached_init_cv),
            "target_cv_A": TARGET_CV_A,
            "pairs": self.pairs.tolist(),
            "targets_A": self.targets.tolist(),
            "starts_A": self.starts_ref.tolist(),
            "weights": self.weights.tolist(),
        }


def main():
    import argparse, json
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--no-minimize", action="store_true")
    args = ap.parse_args()
    env = ProteinMultiCVEnv(minimize=not args.no_minimize)
    summary = env.dry_run_summary()
    print(json.dumps({k: v for k, v in summary.items() if k not in ("pairs",)}, indent=2))
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()

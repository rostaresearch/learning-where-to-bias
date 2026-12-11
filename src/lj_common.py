"""Shared LJ13 cluster setup for the unbiased / metaD / DHAM / EDMD runners.

Differences from the restored main_lj_cluster*.py files:
  - **Temperature**: T_Kelvin chosen so that kT/ε == 0.2 (the manuscript value).
    With ε=1.0 kJ/mol, that's T ≈ 24.05 K. The restored code passed bare 0.2
    to LangevinMiddleIntegrator which OpenMM interprets as 0.2 K (~120× too
    cold; system was frozen).
  - **Confinement**: K_CONFINE in kJ/(mol·nm²) directly, no spurious × 4.184.
  - **Basin finding**: run once with a fixed seed, save (A, B) to disk so all
    methods share the same target. The restored code re-did basin finding
    on every run with stochastic results.
  - **CV for biasing**: scalar Cartesian RMSD-to-basin-B, computed with
    OpenMM's built-in RMSDForce (Kabsch-aligned). Acts directly as the slow
    coordinate the bias is placed on. The 78-pairwise-distance version of
    the manuscript collapses to this same scalar via a fixed reference.

The LJ "reduced units" map onto OpenMM SI-like quantities by fixing:
    σ_LJ = 1.0  nm
    ε_LJ = 1.0  kJ/mol
    mass = 1.0  amu
which is what the restored code intended; T must then be in Kelvin such
that kT/ε = (R · T)/1.0 = desired reduced T.
"""
import os
import pickle
import json

import numpy as np
from scipy.spatial.distance import pdist

import openmm as mm
import openmm.unit as unit


# ---------- LJ system constants ----------
N_PARTICLES = 13
SIGMA_LJ_NM = 1.0
EPSILON_LJ_KJMOL = 1.0
MASS_AMU = 1.0
K_CONFINE_KJ_PER_NM2 = 0.5   # gentle box; reduced units, kJ/(mol·nm^2)
FRICTION_PER_PS = 1.0
DT_PS = 0.005

# Reduced temperature target (in units of ε/k_B). 0.2 is the manuscript value.
REDUCED_T = 0.2
GAS_CONSTANT_KJ_PER_MOL_K = 8.31446261815e-3
# Kelvin temperature giving kT/ε = REDUCED_T:
TEMP_K = REDUCED_T * EPSILON_LJ_KJMOL / GAS_CONSTANT_KJ_PER_MOL_K   # ≈ 24.05 K


def create_lj_system(n_particles=N_PARTICLES,
                     epsilon=EPSILON_LJ_KJMOL,
                     sigma=SIGMA_LJ_NM,
                     k_confine=K_CONFINE_KJ_PER_NM2):
    """LJ13 with all-pairs NonbondedForce + soft harmonic confinement.

    No charges, no exclusions. Confinement holds the cluster near origin so
    it doesn't evaporate at finite T.
    """
    system = mm.System()
    for _ in range(n_particles):
        system.addParticle(MASS_AMU * unit.amu)

    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
    for _ in range(n_particles):
        nb.addParticle(0.0, sigma * unit.nanometer,
                       epsilon * unit.kilojoule_per_mole)
    system.addForce(nb)

    confine = mm.CustomExternalForce("0.5 * k * (x^2 + y^2 + z^2)")
    confine.addGlobalParameter("k", k_confine)
    for i in range(n_particles):
        confine.addParticle(i, [])
    system.addForce(confine)

    return system


def make_context(system, seed, dt_ps=DT_PS, friction=FRICTION_PER_PS, temp_K=TEMP_K,
                 platforms=(('OpenCL', {'Precision': 'mixed'}),
                            ('CUDA',   {'Precision': 'mixed'}),
                            ('CPU',    {}),
                            ('Reference', {}))):
    integrator = mm.LangevinMiddleIntegrator(
        temp_K * unit.kelvin,
        friction / unit.picosecond,
        dt_ps * unit.picosecond,
    )
    integrator.setRandomNumberSeed(int(seed))
    for name, props in platforms:
        try:
            plat = mm.Platform.getPlatformByName(name)
            ctx = mm.Context(system, integrator, plat, props)
            return ctx, integrator, name
        except Exception:
            continue
    raise RuntimeError("no OpenMM platform initialised for LJ system")


# ---------- basin discovery (run once, cached on disk) ----------
def _pdist_rmsd(p1, p2):
    """Permutation-invariant similarity via pairwise-distance vectors."""
    return float(np.sqrt(np.mean((pdist(p1) - pdist(p2)) ** 2)))


def find_two_minima(n_attempts=200, melt_temp_factor=20.0, seed=0,
                    distinctness_threshold=0.15):
    """Quench-from-melt to discover two distinct LJ13 minima.

    Each attempt: heat to melt_temp_factor × TEMP_K, run 2000 steps to lose
    correlation, quench with LocalEnergyMinimizer. If the quenched cluster's
    pairwise-distance vector is at least `distinctness_threshold` from any
    previously-found minimum, keep it as a new basin.

    Returns ((dist_A, pos_A, E_A), (dist_B, pos_B, E_B)) where pos_* is
    (N, 3) in nm and dist_* is the (78,) pdist vector.
    """
    rng = np.random.default_rng(int(seed))
    system = create_lj_system()
    context, integrator, _ = make_context(system, seed=seed)

    pos = rng.normal(0.0, SIGMA_LJ_NM, (N_PARTICLES, 3))
    context.setPositions(pos * unit.nanometer)
    mm.LocalEnergyMinimizer.minimize(context, maxIterations=5000)

    minima = []
    for i in range(n_attempts):
        # Melt
        context.setVelocitiesToTemperature(TEMP_K * melt_temp_factor * unit.kelvin)
        integrator.step(2000)
        # Quench
        mm.LocalEnergyMinimizer.minimize(context, maxIterations=5000)
        st = context.getState(getPositions=True, getEnergy=True)
        p = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        e = st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        d = pdist(p)
        is_new = True
        for (d_old, _p_old, _e_old) in minima:
            if _pdist_rmsd(p, _p_old) < distinctness_threshold:
                is_new = False
                break
        if is_new:
            minima.append((d, p, e))
            print(f"  [find_minima] attempt {i+1}: NEW basin, E={e:+.3f} kJ/mol "
                  f"(have {len(minima)})")
        if len(minima) >= 2:
            break

    if len(minima) < 2:
        raise RuntimeError(f"only found {len(minima)} distinct minima in {n_attempts} attempts")
    # Sort by energy: A = lowest, B = next
    minima.sort(key=lambda m: m[2])
    return minima[0], minima[1]


# Absolute path: this cache must be shared across all seeds/runners and
# across whatever CWD a launcher script happens to use. A relative path
# caused different runs to silently create different basin caches.
BASIN_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "lj_basins.npz")


def get_or_make_basins(cache_path=BASIN_CACHE, seed=0, force=False):
    """Discover and cache A, B. Subsequent calls just load."""
    if (not force) and os.path.exists(cache_path):
        d = np.load(cache_path)
        A = (d['dist_A'], d['pos_A'], float(d['E_A']))
        B = (d['dist_B'], d['pos_B'], float(d['E_B']))
        print(f"  [basins] loaded from {cache_path}: E_A={A[2]:+.3f}  E_B={B[2]:+.3f}  "
              f"pdist-RMSD(A,B)={float(np.sqrt(np.mean((A[0] - B[0])**2))):.3f}")
        return A, B
    print(f"  [basins] not cached; running find_two_minima (seed={seed})...")
    A, B = find_two_minima(seed=seed)
    np.savez(cache_path,
             dist_A=A[0], pos_A=A[1], E_A=A[2],
             dist_B=B[0], pos_B=B[1], E_B=B[2])
    print(f"  [basins] saved to {cache_path}: E_A={A[2]:+.3f}  E_B={B[2]:+.3f}  "
          f"pdist-RMSD(A,B)={float(np.sqrt(np.mean((A[0] - B[0])**2))):.3f}")
    return A, B


# ---------- the CV used by all biased runners ----------
def make_rmsd_force_to_reference(pos_ref_nm, particles=None):
    """OpenMM RMSDForce that returns the Cartesian RMSD of the system's
    current positions to a reference (Kabsch-aligned, permutation-respecting).

    pos_ref_nm : (N, 3) reference positions in nm.
    particles  : indices to include (default all).
    """
    n = pos_ref_nm.shape[0]
    if particles is None:
        particles = list(range(n))
    ref_quantity = (pos_ref_nm * unit.nanometer)
    force = mm.RMSDForce(ref_quantity, particles)
    return force


def rmsd_to_reference(pos_nm, pos_ref_nm):
    """Compute Kabsch-aligned RMSD numerically (for analysis / success check).

    pos_nm, pos_ref_nm : (N, 3) arrays in nm.
    """
    P = np.asarray(pos_nm, dtype=float)
    Q = np.asarray(pos_ref_nm, dtype=float)
    # centre
    P = P - P.mean(axis=0, keepdims=True)
    Q = Q - Q.mean(axis=0, keepdims=True)
    # Kabsch via SVD
    H = P.T @ Q
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    P_aligned = P @ R.T
    return float(np.sqrt(np.mean(np.sum((P_aligned - Q) ** 2, axis=1))))


# ---------- success criterion ----------
def sustained_hit_lj(rmsd_to_B, threshold=0.15, required_consecutive=20):
    """Frame-by-frame analog of sustained_hit_metrics for LJ. Returns dict
    with hit info given the per-frame RMSD-to-B time series."""
    rmsd = np.asarray(rmsd_to_B, dtype=float).ravel()
    hit_mask = rmsd < threshold
    max_consec = 0
    cur = 0
    completion = None
    for i, h in enumerate(hit_mask):
        if h:
            cur += 1
            max_consec = max(max_consec, cur)
            if cur >= required_consecutive and completion is None:
                completion = i
        else:
            cur = 0
    return {
        'min_rmsd_to_B': float(rmsd.min()),
        'max_consec': int(max_consec),
        'hit_detected': completion is not None,
        'completion_frame_idx': completion,
        'mean_rmsd_to_B': float(rmsd.mean()),
    }


if __name__ == "__main__":
    # CLI: cache basins
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true",
                   help="re-discover basins even if cache exists")
    p.add_argument("--cache", type=str, default=BASIN_CACHE)
    args = p.parse_args()
    A, B = get_or_make_basins(cache_path=args.cache, seed=args.seed, force=args.force)
    print(json.dumps({
        "E_A": A[2], "E_B": B[2],
        "pdist_rmsd_AB": float(np.sqrt(np.mean((A[0] - B[0])**2))),
        "cartesian_rmsd_AB_kabsch": rmsd_to_reference(A[1], B[1]),
    }, indent=2))

"""
T6 / Gap 1: collect per-frame mechanistic features along the RL phosphate-release path and
along an unbiased reference, as the input to a protein pathway-conservation analysis (the
Ras analogue of the 2D-analytical Omega_J).

For each release episode (hand expert on the 2-CV env) we log, per action, a vector of
Mg-centric distances that describe the shell and the switch regions, plus the water
coordination number. We also collect an unbiased reference from the bound state (no bias).
The output feeds two analyses, cheapest first:
  (a) per-residue / per-contact ORDER comparison: which contacts break and form, and in what
      order, along the RL path vs the unbiased reference (needs only these distances);
  (b) a low-dimensional MSM committor / reactive-current overlap (Omega_J analogue) if we
      want the full pathway metric.

This script only COLLECTS features. The analysis is a separate step (analyze_release_path.py,
to follow), so we can iterate on the metric without re-running MD.

Feature atoms (0-based, verified against this PSF):
  Mg 7799, P(H2PO4) 7840, GDP O3B 7839, GDP O2B 7838, GDP O1A 7833, Ser17-OG 241, Thr35-OG1 526
plus CN(Mg-water) with the rational switch.

Usage:
  $env:PYTHONPATH="src"; python src/collect_release_features.py --episodes 5 --unbiased-ps 60
"""
import argparse, os, time
import numpy as np
import openmm.unit as unit

from env_protein_mgcv import (ProteinMgCVEnv, hand_action_norm, MG_INDEX, P_INDEX, GDP_O3B)

# mechanistic feature set: name -> (atom_i, atom_j); all Mg-centric distances in Angstrom
FEATURE_PAIRS = [
    ("Mg_P",     MG_INDEX, P_INDEX),   # CV1, the release coordinate
    ("Mg_O3B",   MG_INDEX, GDP_O3B),   # CV2, the usurper beta-oxygen
    ("Mg_O2B",   MG_INDEX, 7838),      # native beta-oxygen (monodentate in GDP shell)
    ("Mg_O1A",   MG_INDEX, 7833),      # GDP alpha-oxygen (joins in the over-chelated artifact)
    ("Mg_Ser17", MG_INDEX, 241),       # P-loop anchor (stays bound in both states)
    ("Mg_Thr35", MG_INDEX, 526),       # switch I; disengages on GTP->GDP (Edina's ground truth)
]


def features_from_positions(pos_A, wat_idx):
    d = {}
    for name, i, j in FEATURE_PAIRS:
        d[name] = float(np.linalg.norm(pos_A[i] - pos_A[j]))
    dw = np.linalg.norm(pos_A[wat_idx] - pos_A[MG_INDEX], axis=1)
    d["CN_water"] = float(np.sum(1.0 / (1.0 + (dw / 2.6) ** 16)))
    return d


def positions_A(env):
    st = env.sim.context.getState(getPositions=True)
    return np.asarray(st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)) * 10.0


def collect_release(env, n_episodes, max_actions, seed0=30000):
    """Hand-expert 2-CV release paths; per-action feature vectors."""
    names = [p[0] for p in FEATURE_PAIRS] + ["CN_water"]
    trajs = []
    for ep in range(n_episodes):
        env.rng = np.random.default_rng(seed0 + ep)
        env.reset()
        feats = [features_from_positions(positions_A(env), env._wat_idx)]  # bound frame
        info = {"reached": False}
        t0 = time.time()
        for t in range(max_actions):
            _, r, done, info = env.step(hand_action_norm(env))
            feats.append(features_from_positions(positions_A(env), env._wat_idx))
            if done:
                break
        arr = np.array([[f[n] for n in names] for f in feats], dtype=np.float32)
        trajs.append({"policy": "rl_release", "seed": seed0 + ep,
                      "feats": arr, "names": names, "reached": bool(info.get("reached", False))})
        print(f"[release {ep+1}/{n_episodes}] frames={len(feats)} "
              f"final Mg_P={arr[-1,0]:.2f} CN={arr[-1,-1]:.2f} reached={trajs[-1]['reached']} "
              f"({(time.time()-t0)/60:.1f} min)", flush=True)
    return trajs


def collect_unbiased(env, ps, log_ps, seed=40000):
    """Plain MD from the bound state, no bias; the reference the RL path is compared against."""
    names = [p[0] for p in FEATURE_PAIRS] + ["CN_water"]
    env.rng = np.random.default_rng(seed)
    env.reset()
    for (f, i, j) in env._bias_forces:                 # make sure no bias is active
        for k in range(f.getNumBonds()):
            f.setBondParameters(k, i, j, [0.0, 0.5, 0.05])
        f.updateParametersInContext(env.sim.context)
    steps_per_log = max(1, int(round(log_ps / 0.002)))
    n_logs = max(1, int(round(ps / log_ps)))
    feats = [features_from_positions(positions_A(env), env._wat_idx)]
    t0 = time.time()
    for b in range(n_logs):
        env.sim.integrator.step(steps_per_log)
        feats.append(features_from_positions(positions_A(env), env._wat_idx))
        if (b + 1) % 5 == 0:
            print(f"[unbiased {(b+1)*log_ps:5.1f}ps] Mg_P={feats[-1]['Mg_P']:.2f} "
                  f"CN={feats[-1]['CN_water']:.2f}  ({(time.time()-t0)/60:.1f} min)", flush=True)
    arr = np.array([[f[n] for n in names] for f in feats], dtype=np.float32)
    return [{"policy": "unbiased", "seed": seed, "feats": arr, "names": names, "reached": False}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=5, help="RL release episodes")
    ap.add_argument("--max-actions", type=int, default=60)
    ap.add_argument("--propagation-steps", type=int, default=1000)
    ap.add_argument("--dcdfreq", type=int, default=50)
    ap.add_argument("--unbiased-ps", type=float, default=60.0, help="unbiased reference length")
    ap.add_argument("--unbiased-log-ps", type=float, default=2.0)
    ap.add_argument("--out", default="results_protein_mcv/release_features.npz")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    env = ProteinMgCVEnv(verbose=True, cv2_enabled=True,
                         propagation_steps=args.propagation_steps, dcdfreq=args.dcdfreq)

    print(f"[collect] {args.episodes} RL release paths + {args.unbiased_ps:.0f} ps unbiased ref")
    trajs = collect_release(env, args.episodes, args.max_actions)
    trajs += collect_unbiased(env, args.unbiased_ps, args.unbiased_log_ps)

    np.savez(args.out, trajs=np.array(trajs, dtype=object),
             feature_names=np.array(trajs[0]["names"]))
    n_rl = sum(t["policy"] == "rl_release" for t in trajs)
    print(f"\nwrote {args.out}  ({n_rl} RL paths + 1 unbiased ref, "
          f"features: {', '.join(trajs[0]['names'])})")
    print("next: analyze_release_path.py for the contact-order / Omega_J comparison (Gap 1)")


if __name__ == "__main__":
    main()

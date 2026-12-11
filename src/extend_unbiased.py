"""
T1 / Gap 4: the matched Ras-1D vs Ras-2D contrast on the corrected physics.

Drive the phosphate out with the hand expert, then REMOVE ALL BIAS and run plain MD from
that endpoint, watching whether the phosphate stays out (2-CV, Mg-shell repaired) or rebounds
(Mg-P only, shell not repaired). Same env, same corrected physics; the only difference is
whether the second coordinate (the Mg shell) was driven. This is the like-for-like Edina asked
for: "1D reaches but rebounds; 2D makes it stick."

Two phases per run:
  1. biased: hand expert drives CV1 to the RELEASE DEPTH (CV2 on or off per --cv2)
  2. unbiased: zero every bias hill, keep the endpoint positions/velocities, run plain MD

RELEASE DEPTH (--release-cv1, default 12.5 A). This is deliberately NOT the env's 8 A
training target. Two reasons, both bugs in the runs before 2026-08-21:

  * 8 A is inside the recapture range. The pre-fix runs released at 7.4-8.3 A and every one
    of them fell back to ~5.5 A; only the runs that happened to drift past 10 A held. The
    agreed protocol is to push the phosphate to 12-13 A first, so "does it come back?" is a
    question about the free-energy surface and not about how close we parked it.
  * The old code released on the ENV's `done` flag, which is not the same event in the two
    arms: the 1D arm terminates the moment CV1 >= 8 - 0.6 = 7.4 A, while the 2D arm also has
    to wait for a water (CN >= 2.8). That released the 2D arm ~1.7 A further out on average
    and confounded the whole 1D-vs-2D contrast. Release is now a single explicit CV1
    threshold applied identically to both arms; the env `done` flag is ignored.

Run BOTH arms, then plot with plot_extend.py:
  $env:PYTHONPATH="src"; python src/extend_unbiased.py --cv2 0 --tag cv1only --unbiased-ps 100
  $env:PYTHONPATH="src"; python src/extend_unbiased.py --cv2 1 --tag 2cv     --unbiased-ps 100

Cost: reaching 12.5 A takes ~75-90 deposits at 2 ps each (~150-180 ps of biased MD), so the
biased phase is roughly 2.5x longer than the old 8 A runs. Results save incrementally.
"""
import argparse, os, sys, json, time
import numpy as np
import openmm.unit as unit

# The env sizes its Gaussian-hill slot arrays from MGCV_MAX_ACTIONS at import time
# (N_BIAS_SLOTS = MAX_ACTIONS_PER_EPISODE) and then SILENTLY reuses the last slot once the
# budget runs out -- so a 60-slot env driven for 90 actions keeps overwriting hill 59 and
# stops making progress. Reaching 12-13 A needs ~75-90 deposits, so raise the budget here,
# before the import, from the same --max-actions the driver will use.
_MAXA = "120"
for _i, _a in enumerate(sys.argv[1:]):
    if _a == "--max-actions" and _i + 2 < len(sys.argv):
        _MAXA = sys.argv[_i + 2]
    elif _a.startswith("--max-actions="):
        _MAXA = _a.split("=", 1)[1]
os.environ["MGCV_MAX_ACTIONS"] = _MAXA

from env_protein_mgcv import (ProteinMgCVEnv, hand_action_norm,
                             MG_INDEX, P_INDEX, GDP_O3B, TARGET_CV1_A, TARGET_CN)

# full Mg shell, so the unbiased extension can answer Edina's Thr35 pre-check.
# each logged frame is [ps, cv1(Mg-P), cv2(Mg-O3B), cn, Mg-Thr35, Mg-O2B, Mg-Ser17]
MG_THR35 = 526    # switch I; Edina's CV3 candidate
MG_O2B   = 7838   # native beta-oxygen (GDP shell keeps one)
MG_SER17 = 241    # P-loop anchor (stays bound)


def cvs_from_context(env):
    """Mg-centric shell distances (Angstrom) + water CN from the live context."""
    st = env.sim.context.getState(getPositions=True)
    p = np.asarray(st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)) * 10.0
    cv1 = float(np.linalg.norm(p[MG_INDEX] - p[P_INDEX]))
    cv2 = float(np.linalg.norm(p[MG_INDEX] - p[GDP_O3B]))
    d = np.linalg.norm(p[env._wat_idx] - p[MG_INDEX], axis=1)
    cn = float(np.sum(1.0 / (1.0 + (d / 2.6) ** 16)))
    thr35 = float(np.linalg.norm(p[MG_INDEX] - p[MG_THR35]))
    o2b = float(np.linalg.norm(p[MG_INDEX] - p[MG_O2B]))
    ser17 = float(np.linalg.norm(p[MG_INDEX] - p[MG_SER17]))
    return cv1, cv2, cn, thr35, o2b, ser17


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv2", type=int, choices=[0, 1], required=True,
                    help="1 = full 2-CV (Mg-P + Mg-shell); 0 = Mg-P only (the 1D control)")
    ap.add_argument("--tag", required=True, help="label, e.g. cv1only or 2cv")
    ap.add_argument("--max-actions", type=int, default=120,
                    help="hard ceiling on biased deposits; also sizes the env hill-slot arrays")
    ap.add_argument("--release-cv1", type=float, default=12.5,
                    help="drive CV1 to THIS depth (A) before removing the bias -- the agreed "
                         "12-13 A protocol, applied identically to both arms. NOT the env's "
                         "8 A training target.")
    ap.add_argument("--propagation-steps", type=int, default=1000)   # 2 ps/action, the working rate
    ap.add_argument("--dcdfreq", type=int, default=50)
    ap.add_argument("--unbiased-ps", type=float, default=100.0,
                    help="length of the bias-off extension in picoseconds")
    ap.add_argument("--unbiased-log-ps", type=float, default=2.0,
                    help="log CV1/CV2/CN every this many ps in the unbiased phase")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out-dir", default="results_protein_mcv")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, f"extend_{args.tag}.json")

    env = ProteinMgCVEnv(verbose=True, cv2_enabled=bool(args.cv2),
                         propagation_steps=args.propagation_steps, dcdfreq=args.dcdfreq)
    env.rng = np.random.default_rng(args.seed)
    env.reset()
    print(f"[cfg] cv2_enabled={bool(args.cv2)} tag={args.tag} seed={args.seed}  "
          f"release_cv1={args.release_cv1:.2f} A (env training target {TARGET_CV1_A:.1f} A)  "
          f"max_actions={args.max_actions} slots={env.N_BIAS_SLOTS}  "
          f"start CV1={env.current_cv1:.2f} CV2={env.current_cv2:.2f} CN={env.current_cn:.2f}",
          flush=True)
    if env.N_BIAS_SLOTS < args.max_actions:
        raise RuntimeError(f"hill slots ({env.N_BIAS_SLOTS}) < max_actions ({args.max_actions}); "
                           "later deposits would silently overwrite the last slot")

    # ---- phase 1: biased drive to the RELEASE DEPTH ----
    # The env `done` flag is deliberately IGNORED: it fires at CV1 >= 7.4 A in the 1D arm but
    # additionally waits for a water (CN >= 2.8) in the 2D arm, so it releases the two arms at
    # different depths. Release on one explicit CV1 threshold instead, identical in both arms.
    biased = []   # [ps, cv1, cv2(Mg-O3B), cn, Mg-Thr35, Mg-O2B, Mg-Ser17]
    ps_per_action = args.propagation_steps * 0.002
    t0 = time.time()
    released = False
    for t in range(args.max_actions):
        _, r, _done_ignored, info = env.step(
            hand_action_norm(env, hold_cv1_at=args.release_cv1))
        cv1, cv2, cn, thr35, o2b, ser17 = cvs_from_context(env)
        biased.append([(t + 1) * ps_per_action, cv1, cv2, cn, thr35, o2b, ser17])
        print(f"[biased {t+1:3d}] CV1={cv1:5.2f}/{args.release_cv1:.1f} CV2={cv2:5.2f} "
              f"CN={cn:4.2f} Thr35={thr35:4.2f}  wall={(time.time()-t0)/60:.1f}min", flush=True)
        if cv1 >= args.release_cv1:
            released = True
            break
    endpoint_cv1 = env.current_cv1
    if not released:
        print(f"[WARN] budget exhausted at CV1={endpoint_cv1:.2f} A without reaching the "
              f"{args.release_cv1:.2f} A release depth -- this run is NOT matched to the others "
              f"and must not be pooled with them. Raise --max-actions.", flush=True)
    print(f"[endpoint] CV1={endpoint_cv1:.2f} CV2={env.current_cv2:.2f} CN={env.current_cn:.2f} "
          f"released={released}", flush=True)

    # ---- phase 2: remove ALL bias, keep positions/velocities, run plain MD ----
    for (f, i, j) in env._bias_forces:                 # zero every hill in the live context
        for k in range(f.getNumBonds()):
            f.setBondParameters(k, i, j, [0.0, 0.5, 0.05])
        f.updateParametersInContext(env.sim.context)

    steps_per_log = max(1, int(round(args.unbiased_log_ps / 0.002)))
    n_logs = max(1, int(round(args.unbiased_ps / args.unbiased_log_ps)))
    unbiased = []
    t1 = time.time()
    for b in range(n_logs):
        env.sim.integrator.step(steps_per_log)
        cv1, cv2, cn, thr35, o2b, ser17 = cvs_from_context(env)
        unbiased.append([(b + 1) * args.unbiased_log_ps, cv1, cv2, cn, thr35, o2b, ser17])
        if (b + 1) % 5 == 0 or b == n_logs - 1:
            print(f"[unbiased {(b+1)*args.unbiased_log_ps:5.1f}ps] CV1={cv1:5.2f} "
                  f"CV2={cv2:5.2f} CN={cn:4.2f} Thr35={thr35:4.2f}  "
                  f"wall={(time.time()-t1)/60:.1f}min", flush=True)
        with open(out, "w") as fjson:
            json.dump({"tag": args.tag, "cv2_enabled": bool(args.cv2), "seed": args.seed,
                       "propagation_steps": args.propagation_steps,
                       "endpoint_cv1": endpoint_cv1,
                       "release_cv1": args.release_cv1, "released": released,
                       "max_actions": args.max_actions,
                       "biased": biased, "unbiased": unbiased,
                       "target_cv1": TARGET_CV1_A, "target_cn": TARGET_CN}, fjson, indent=2)

    final_cv1 = unbiased[-1][1]
    # "Came back" means it fell out of the unbound region, not that it drifted a little from
    # wherever we parked it -- so score it against the 8 A unbound threshold, not the release
    # depth (which is now 12.5 A and would make every run look like a rebound).
    rebounded = final_cv1 < TARGET_CV1_A - 0.6
    print("\n================ RESULT ================")
    print(f"  {args.tag}: released at CV1={endpoint_cv1:.2f} (target {args.release_cv1:.2f}) "
          f"-> after {args.unbiased_ps:.0f} ps unbiased CV1={final_cv1:.2f}")
    print(f"  rebounded below the {TARGET_CV1_A - 0.6:.1f} A unbound threshold? {rebounded}  "
          f"(stayed out if False)")
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()

"""
Test the hypothesis that protein_trajs_clipped.npz falls short of the 12 A target
only because the run was too short.

The collected trajectories are 32-64 ps. The env's own design length is
MAX_ACTIONS_PER_EPISODE=80 x PROPAGATION_STEPS=5000 x 2 fs = 800 ps, so the
shipped data used 4-8% of the intended sampling.

This runs the hand policy under threshold_clipped for --max-actions actions and
logs CV1/CV2 per frame so we can see whether CV1 keeps climbing to 12 A or
plateaus (= a real barrier / insufficient amp ceiling, not a runtime problem).

Usage:
  PYTHONPATH=src python src/run_longer_unbinding.py --max-actions 40 --out figures/long_run.npz
"""
import argparse, os, time
import numpy as np

from env_protein_two_feature import (ProteinTwoFeatureEnv, PROPAGATION_STEPS,
                                     TARGET_CV1_A, TARGET_CV2_A)
from hand_policy_two_feature import hand_action_norm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-actions", type=int, default=40)
    ap.add_argument("--profile", default="threshold_clipped")
    # NOTE: deposition RATE is the driver, not elapsed time. collect_protein_trajs.py
    # defaults to 1000 steps (2 ps) per Gaussian; env default is 5000 (10 ps), i.e. 5x
    # LESS bias per ps. Match the collector to reproduce protein_trajs_clipped.npz.
    ap.add_argument("--propagation-steps", type=int, default=1000)
    ap.add_argument("--dcdfreq", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="figures/long_run.npz")
    args = ap.parse_args()

    env = ProteinTwoFeatureEnv(composite_profile=args.profile, verbose=True,
                               propagation_steps=args.propagation_steps,
                               dcdfreq=args.dcdfreq)
    ps_per_action = args.propagation_steps * 0.002
    print(f"[cfg] {args.propagation_steps} steps = {ps_per_action:.1f} ps per Gaussian; "
          f"{args.max_actions} actions = {args.max_actions*ps_per_action:.0f} ps total")
    env.reset()
    cv1, cv2, V, act_idx = [], [], [], []
    t0 = time.time()
    for t in range(args.max_actions):
        a = hand_action_norm(env.current_composite)
        _, r, done, info = env.step(a)
        for fr in info["trace"]:
            cv1.append(fr["cv1_A"]); cv2.append(fr["cv2_A"]); act_idx.append(t)
        el = time.time() - t0
        print(f"[{t+1:3d}/{args.max_actions}] CV1={cv1[-1]:6.2f}  CV2={cv2[-1]:6.2f}  "
              f"t={(t+1)*ps_per_action:6.1f} ps  wall={el/60:5.1f} min  "
              f"done={done}", flush=True)
        if done:
            print(f"*** TERMINATED at action {t+1}: reached={info.get('reached')}")
            break

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(args.out, cv1=np.array(cv1), cv2=np.array(cv2),
             act_idx=np.array(act_idx), profile=args.profile,
             target_cv1=TARGET_CV1_A, target_cv2=TARGET_CV2_A,
             prop_steps=PROPAGATION_STEPS, wall_s=time.time() - t0)
    print(f"\nWrote {args.out}")
    print(f"CV1: {cv1[0]:.2f} -> {cv1[-1]:.2f} A  (target {TARGET_CV1_A})")
    print(f"CV2: {cv2[0]:.2f} -> {cv2[-1]:.2f} A")


if __name__ == "__main__":
    main()

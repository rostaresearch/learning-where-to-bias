"""
One-episode proof: does the full GDP product (Pi out AND a water into the Mg shell,
CN 2->3) reproduce on the Tier-0-fixed PME/PBC env, using the Mg-shell 2-CV design?

Hand expert on ProteinMgCVEnv, 2 ps deposition spacing (the rate shown to work).
Saves per-action (cv1, cv2, cn) and prints a verdict. A SUCCESS proves the mechanism
survives correct electrostatics; a MISS is within the ~37% miss rate (Edina 5/8), not a
bug -- so read the trajectory, not just the pass/fail.

Usage: PYTHONPATH=src python src/run_mgcv_proof.py --max-actions 45 --seed 1
"""
import argparse, os, time
import numpy as np
from env_protein_mgcv import (ProteinMgCVEnv, hand_action_norm,
                             TARGET_CV1_A, TARGET_CN, TARGET_CV2_A)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-actions", type=int, default=45)
    ap.add_argument("--propagation-steps", type=int, default=1000)   # 2 ps/action
    ap.add_argument("--dcdfreq", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="figures/mgcv_proof.npz")
    args = ap.parse_args()

    env = ProteinMgCVEnv(rng=np.random.default_rng(args.seed), verbose=True,
                         propagation_steps=args.propagation_steps, dcdfreq=args.dcdfreq)
    np.random.seed(args.seed)
    env.reset()
    print(f"[cfg] {args.propagation_steps} steps = {args.propagation_steps*0.002:.1f} ps/action; "
          f"max {args.max_actions} actions; seed {args.seed}", flush=True)
    print(f"[start] CV1={env.current_cv1:.2f} CV2(Mg-O3B)={env.current_cv2:.2f} "
          f"CN={env.current_cn:.2f}", flush=True)

    cv1, cv2, cn = [], [], []
    t0 = time.time()
    reached = False
    for t in range(args.max_actions):
        _, r, done, info = env.step(hand_action_norm(env))
        cv1.append(info["cv1"]); cv2.append(info["cv2"]); cn.append(info["cn"])
        el = (time.time() - t0) / 60.0
        print(f"[act {t+1:2d}/{args.max_actions}] CV1={info['cv1']:5.2f} CV2={info['cv2']:5.2f} "
              f"CN={info['cn']:4.2f}  r1={'Y' if info['reached1'] else '.'} "
              f"r2={'Y' if info['reached2'] else '.'}  t={(t+1)*args.propagation_steps*0.002:5.1f}ps "
              f"wall={el:4.1f}min", flush=True)
        if done:
            reached = bool(info["reached"])
            break

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(args.out, cv1=np.array(cv1), cv2=np.array(cv2), cn=np.array(cn),
             reached=reached, seed=args.seed, prop_steps=args.propagation_steps)
    c1, c2, cc = cv1[-1], cv2[-1], cn[-1]
    print(f"\nVERDICT: reached={reached}  final CV1={c1:.2f}/{TARGET_CV1_A} "
          f"CV2={c2:.2f}  CN={cc:.2f}/{TARGET_CN}", flush=True)
    print(f"VERDICT: Pi_out={c1>=TARGET_CV1_A-0.6}  water_in(CN>=2.8)={cc>=TARGET_CN}  "
          f"max_CV1={max(cv1):.2f}  max_CN={max(cn):.2f}", flush=True)
    print(f"VERDICT: wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()

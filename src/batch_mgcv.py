"""
Full N-episode batch on the PME/PBC-corrected Mg-shell 2-CV env (env_protein_mgcv),
hand expert, honest success rate. Success = Pi out (CV1>=~8) AND a water in (CN>=2.8).

One run does everything -- no per-seed editing. Mirrors the pooled-rate summary of
Edina's smoke_mgcv.py, but on OUR fixed base.

PyCharm: Run config -> Environment variables: PYTHONPATH=src ; Parameters (optional):
         --episodes 8 --max-actions 60
Terminal: PYTHONPATH=src python src/batch_mgcv.py --episodes 8 --max-actions 60
"""
import argparse, os, time
import numpy as np
import openmm
from env_protein_mgcv import (ProteinMgCVEnv, hand_action_norm,
                             TARGET_CV1_A, TARGET_CN)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--max-actions", type=int, default=60)
    ap.add_argument("--propagation-steps", type=int, default=1000)   # 2 ps/action
    ap.add_argument("--dcdfreq", type=int, default=50)
    ap.add_argument("--seed0", type=int, default=1)
    ap.add_argument("--out", default="figures/mgcv_batch.npz")
    args = ap.parse_args()

    env = ProteinMgCVEnv(verbose=True, propagation_steps=args.propagation_steps,
                         dcdfreq=args.dcdfreq)
    rows = []          # (reached, crashed, cv1, cv2, cn, n_actions)
    trajs = []
    t_all = time.time()

    for ep in range(args.episodes):
        env.rng = np.random.default_rng(args.seed0 + ep)   # independent velocities
        env.reset()
        print(f"\n=== episode {ep+1}/{args.episodes} (seed {args.seed0+ep}): "
              f"CV1={env.current_cv1:.2f} CV2={env.current_cv2:.2f} CN={env.current_cn:.2f} ===",
              flush=True)
        cv1s, cns = [], []
        info = {"reached": False, "cv1": env.current_cv1, "cv2": env.current_cv2,
                "cn": env.current_cn}
        crashed = False
        t0 = time.time()
        t = 0
        for t in range(args.max_actions):
            try:
                _, r, done, info = env.step(hand_action_norm(env))
            except openmm.OpenMMException as e:      # NaN = failed episode, keep going
                crashed = True
                print(f"  !! NaN at action {t} -> episode FAILED", flush=True)
                break
            cv1s.append(info["cv1"]); cns.append(info["cn"])
            if (t + 1) % 5 == 0 or done:
                print(f"  act {t+1:2d}: CV1={info['cv1']:5.2f} CV2={info['cv2']:5.2f} "
                      f"CN={info['cn']:4.2f} r1={'Y' if info['reached1'] else '.'} "
                      f"r2={'Y' if info['reached2'] else '.'}  wall={(time.time()-t0)/60:4.1f}min",
                      flush=True)
            if done:
                break
        reached = bool(info.get("reached", False)) and not crashed
        rows.append((reached, crashed, info["cv1"], info["cv2"], info["cn"], t + 1))
        trajs.append({"cv1": np.array(cv1s), "cn": np.array(cns),
                      "reached": reached, "seed": args.seed0 + ep})
        print(f"--- ep {ep+1}: CV1={info['cv1']:.2f}/{TARGET_CV1_A} CN={info['cn']:.2f}/{TARGET_CN} "
              f"reached={reached}{' [CRASHED]' if crashed else ''}", flush=True)

    n = len(rows); nr = sum(r[0] for r in rows); nc = sum(r[1] for r in rows)
    steps = [r[5] for r in rows if r[0]]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(args.out, trajs=np.array(trajs, dtype=object),
             reached=np.array([r[0] for r in rows]))
    print(f"\n================ BATCH SUMMARY (n={n}) ================", flush=True)
    print(f"  SUCCESS RATE (Pi out AND water in): {nr}/{n} = {nr/n:.2f}", flush=True)
    print(f"  crashed (NaN, counted as failure): {nc}/{n}", flush=True)
    if steps:
        print(f"  actions-to-success: median {int(np.median(steps))} {steps}", flush=True)
    print(f"  total wall: {(time.time()-t_all)/60:.1f} min   wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()

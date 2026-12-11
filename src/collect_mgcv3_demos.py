"""Collect 3-CV expert demos one episode per file (resumable; one file per seed), then assemble the cache that
train_mgcv3_bc.py --skip-collect reads.

  python src/collect_mgcv3_demos.py --seeds 1000-1011 --out checkpoints/mgcv3_demos   # collect (skips done seeds)
  python src/collect_mgcv3_demos.py --assemble --out checkpoints/mgcv3_demos          # -> checkpoints/mgcv3_demos.pkl
Seed ranges can be split across machines (e.g. Markov array tasks); files are merged by --assemble.
"""
import argparse, glob, json, os, pickle, time
import numpy as np
from env_protein_mgcv3 import ProteinMgCV3Env, hand_action_norm, ACTION_DIM, MAX_ACTIONS_PER_EPISODE
from train_mgcv3_bc import collect_expert_demos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1000-1011")
    ap.add_argument("--out", default="checkpoints/mgcv3_demos")
    ap.add_argument("--assemble", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.assemble:
        demos, reached, meta = [], [], []
        for f in sorted(glob.glob(os.path.join(a.out, "demo_s*.pkl"))):
            with open(f, "rb") as fh:
                d = pickle.load(fh)
            demos.append(d["demo"]); reached.append(d["reached"]); meta.append({"seed": d["seed"], "reached": d["reached"], "T": d["demo"]["T"]})
        with open(a.out + ".pkl", "wb") as fh:
            pickle.dump((demos, reached), fh)
        json.dump(meta, open(a.out + "_index.json", "w"), indent=1)
        print(f"assembled {len(demos)} demos, expert success {sum(reached)}/{len(reached)} -> {a.out}.pkl")
        return
    lo, hi = (int(x) for x in a.seeds.split("-"))
    env = None
    for seed in range(lo, hi + 1):
        fn = os.path.join(a.out, f"demo_s{seed}.pkl")
        if os.path.exists(fn):
            print("done already:", fn); continue
        env = env or ProteinMgCV3Env(verbose=False)
        demos, reached = collect_expert_demos(env, 1, MAX_ACTIONS_PER_EPISODE, seed0=seed)
        with open(fn, "wb") as fh:
            pickle.dump({"seed": seed, "demo": demos[0], "reached": reached[0]}, fh)
        print(f"saved {fn} reached={reached[0]}", flush=True)


if __name__ == "__main__":
    main()

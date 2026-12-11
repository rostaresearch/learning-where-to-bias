"""
Powered, reproducible evaluation of a trained Mg-shell 2-CV policy.

The training-time evals used n=8, whose 95% CI spans ~0.5, so no rate (and no BC-vs-DAgger
comparison) is quotable from them. This script runs a large greedy eval (default n=40) of
one checkpoint and writes the rate, Wilson CI, and per-episode CV1/CV2/CN to JSON.

Run it on the SAME seed0 for the BC and the DAgger checkpoints so the two evals are paired
(same velocity streams) and directly comparable:

  $env:PYTHONPATH="src"; python src/eval_mgcv.py --checkpoint checkpoints/transformer_mgcv_bc.pt     --tag bc     --episodes 40
  $env:PYTHONPATH="src"; python src/eval_mgcv.py --checkpoint checkpoints/transformer_mgcv_dagger.pt --tag dagger --episodes 40

Then: PYTHONPATH=src python src/plot_mgcv.py   (draws fig18 if both eval JSONs exist).

COST: every episode is a full MD run (~8-10 min on a laptop). n=40 is ~5-6 h. Overnight.
Results save incrementally, so an interrupted run keeps its completed episodes.
"""
import argparse, os, json, time
import numpy as np
import torch

from env_protein_mgcv import (ProteinMgCVEnv, STATE_DIM, ACTION_DIM,
                             MAX_ACTIONS_PER_EPISODE, TARGET_CV1_A, TARGET_CV1_RADIUS_A,
                             TARGET_CN)
from agents import TransformerAgent
from train import agent_mu, DEVICE


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0, 1.0
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def one_greedy_episode(env, agent, max_actions, seed):
    env.rng = np.random.default_rng(seed)
    env.reset()
    states, prev_acts, prev_rews = [], [], []
    last_a = np.zeros(ACTION_DIM, dtype=np.float32); last_r = 0.0
    info = {"reached": False}
    for t in range(max_actions):
        states.append(env.observe()); prev_acts.append(last_a.copy()); prev_rews.append([last_r])
        h_s = torch.from_numpy(np.array(states, np.float32)).unsqueeze(0).to(DEVICE)
        h_a = torch.from_numpy(np.array(prev_acts, np.float32)).unsqueeze(0).to(DEVICE)
        h_r = torch.from_numpy(np.array(prev_rews, np.float32)).unsqueeze(0).to(DEVICE)
        lengths = torch.tensor([t + 1], dtype=torch.long, device=DEVICE)
        with torch.no_grad():
            a = np.clip(agent_mu(agent, h_s, h_a, h_r, lengths).cpu().numpy()[0],
                        -1.0, 1.0).astype(np.float32)
        _, r, done, info = env.step(a)
        last_a = a; last_r = float(r)
        if done:
            break
    # T2 / Gap 7: bias budget for this episode. Hill amplitudes are in kcal/mol.
    # Peak = largest single hill; integrated = total deposited (comparable to Zhengyu's
    # ~40 kcal/mol peak). 1 kcal/mol ~= 1.68 kT at 300 K.
    amps = [b[0] for b in env.biases]
    if getattr(env, "cv2_enabled", True):
        amps += [b[0] for b in getattr(env, "biases2", [])]
    peak_kcal = float(max(amps)) if amps else 0.0
    integ_kcal = float(sum(amps))
    return {"cv1": float(info["cv1"]), "cv2": float(info["cv2"]), "cn": float(info["cn"]),
            "reached": bool(info["reached"]), "T": t + 1,
            "peak_bias_kcal": peak_kcal, "integrated_bias_kcal": integ_kcal,
            "peak_bias_kT": peak_kcal * 1.678, "integrated_bias_kT": integ_kcal * 1.678}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tag", required=True, help="short label, e.g. bc / dagger")
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--max-actions", type=int, default=60)
    ap.add_argument("--propagation-steps", type=int, default=1000)
    ap.add_argument("--dcdfreq", type=int, default=50)
    ap.add_argument("--seed0", type=int, default=20000,
                    help="use the SAME value for BC and DAgger so the evals are paired")
    ap.add_argument("--out-dir", default="results_protein_mcv")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, f"eval_{args.tag}.json")

    env = ProteinMgCVEnv(verbose=True, propagation_steps=args.propagation_steps,
                         dcdfreq=args.dcdfreq)
    agent = TransformerAgent(STATE_DIM, ACTION_DIM,
                             max_seq_len=MAX_ACTIONS_PER_EPISODE + 1).to(DEVICE)
    agent.load_state_dict(torch.load(args.checkpoint, map_location=DEVICE, weights_only=True))
    agent.eval()
    print(f"[eval] {args.checkpoint}  tag={args.tag}  n={args.episodes}  seed0={args.seed0}")

    eps = []
    t0 = time.time()
    for i in range(args.episodes):
        e = one_greedy_episode(env, agent, args.max_actions, args.seed0 + i)
        eps.append(e)
        k = sum(x["reached"] for x in eps); p, lo, hi = wilson(k, len(eps))
        print(f"  ep {i+1:2d}/{args.episodes}: CV1={e['cv1']:5.2f} CN={e['cn']:4.2f} "
              f"reached={e['reached']}  running {k}/{len(eps)}={p:.2f}  "
              f"wall={(time.time()-t0)/60:.1f}min", flush=True)
        # save incrementally
        k = sum(x["reached"] for x in eps); p, lo, hi = wilson(k, len(eps))
        peak = float(np.mean([x["peak_bias_kcal"] for x in eps]))
        integ = float(np.mean([x["integrated_bias_kcal"] for x in eps]))
        with open(out, "w") as f:
            json.dump({"tag": args.tag, "checkpoint": args.checkpoint,
                       "success": k, "n": len(eps), "rate": p, "ci95": [lo, hi],
                       "seed0": args.seed0, "propagation_steps": args.propagation_steps,
                       "success_criterion": f"CV1>={TARGET_CV1_A-TARGET_CV1_RADIUS_A} AND CN>={TARGET_CN}",
                       "bias_budget": {"mean_peak_kcal": peak, "mean_integrated_kcal": integ,
                                       "mean_peak_kT": peak * 1.678, "mean_integrated_kT": integ * 1.678},
                       "episodes": eps}, f, indent=2)

    k = sum(x["reached"] for x in eps); p, lo, hi = wilson(k, args.episodes)
    peak = float(np.mean([x["peak_bias_kcal"] for x in eps]))
    integ = float(np.mean([x["integrated_bias_kcal"] for x in eps]))
    # failure-mode split
    fail_shell = sum(1 for e in eps if not e["reached"] and e["cv1"] >= TARGET_CV1_A - TARGET_CV1_RADIUS_A)
    fail_pi = sum(1 for e in eps if not e["reached"] and e["cv1"] < TARGET_CV1_A - TARGET_CV1_RADIUS_A)
    print("\n================ EVAL RESULT ================")
    print(f"  {args.tag}: {k}/{args.episodes} = {p:.3f}   95% Wilson CI [{lo:.3f}, {hi:.3f}]")
    print(f"  bias budget: peak {peak:.1f} kcal/mol ({peak*1.678:.1f} kT), "
          f"integrated {integ:.1f} kcal/mol per episode")
    print(f"  failures: shell-repair {fail_shell}, phosphate-release {fail_pi}")
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()

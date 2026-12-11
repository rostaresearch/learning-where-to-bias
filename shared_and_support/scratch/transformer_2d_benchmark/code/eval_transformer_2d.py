"""Greedy rollout of the trained analytical Transformer on the 2D Env2D surface.

For each seed episode, record:
  - reached (bool) + n_actions to reach
  - reaching time in MD steps  = n_actions * MD_STEPS_PER_ACTION
  - the deposited Gaussians     = env.biases  [(x0, y0, amp_kJ, sigma), ...]
  - the position trajectory     (per action, and optionally per MD step)

Dumps eval_transformer_2d.json for downstream reaching-time + Pareto-distortion
analysis (transformer_pareto_2d.py, run locally with numpy).

The Env2D surface (surface.py) is the DHAM2D 9-well benchmark: START (5,4) ->
TARGET (1.1,1.4), barrier ~12.55 kJ/mol. Pure numpy MD, no OpenMM.
"""
import os, sys, json, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import surface as S
from env import (Env2D, ACTION_LOW, ACTION_HIGH, ACTION_DIM, STATE_DIM,
                 MAX_ACTIONS_PER_EPISODE, MD_STEPS_PER_ACTION)
from agents import TransformerAgent
from train import unscale_action, agent_mu

DEVICE = torch.device("cpu")


def greedy_episode(env, agent, seed):
    env.rng = np.random.default_rng(seed)
    env.reset()
    states, prev_acts, prev_rews = [], [], []
    last_action_norm = np.zeros(ACTION_DIM, dtype=np.float32)
    last_reward = 0.0
    traj = [tuple(map(float, env.pos))]
    info = {"reached": False}
    n_actions = 0
    for t in range(MAX_ACTIONS_PER_EPISODE):
        states.append(env.observe())
        prev_acts.append(last_action_norm.copy())
        prev_rews.append([last_reward])
        h_s = torch.from_numpy(np.array(states,    dtype=np.float32)).unsqueeze(0).to(DEVICE)
        h_a = torch.from_numpy(np.array(prev_acts, dtype=np.float32)).unsqueeze(0).to(DEVICE)
        h_r = torch.from_numpy(np.array(prev_rews, dtype=np.float32)).unsqueeze(0).to(DEVICE)
        lengths = torch.tensor([t + 1], dtype=torch.long, device=DEVICE)
        with torch.no_grad():
            a_norm = agent_mu(agent, h_s, h_a, h_r, lengths).cpu().numpy()[0]
        a_norm = np.clip(a_norm, -1.0, 1.0).astype(np.float32)
        a_real = unscale_action(a_norm)
        _, r, done, info = env.step(a_real)
        last_action_norm = a_norm
        last_reward = float(r)
        n_actions = t + 1
        traj.append(tuple(map(float, env.pos)))
        if done:
            break
    reached = bool(info.get("reached", False))
    return {
        "seed": int(seed),
        "reached": reached,
        "n_actions": int(n_actions),
        "reaching_md_steps": int(n_actions * MD_STEPS_PER_ACTION) if reached else None,
        "final_dist_to_target": float(env.distance_to_target()),
        # env.biases: list of (x0, y0, amp_kJ, sigma)
        "biases": [[float(b[0]), float(b[1]), float(b[2]), float(b[3])] for b in env.biases],
        "traj": [[float(x), float(y)] for (x, y) in traj],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="transformer_analytical_dagger.pt")
    ap.add_argument("--n-seeds", type=int, default=20)
    ap.add_argument("--seed0",    type=int, default=0)
    ap.add_argument("--out",      default="eval_transformer_2d.json")
    args = ap.parse_args()

    agent = TransformerAgent(STATE_DIM, ACTION_DIM,
                             max_seq_len=MAX_ACTIONS_PER_EPISODE + 1).to(DEVICE)
    sd = torch.load(args.checkpoint, map_location=DEVICE, weights_only=True)
    agent.load_state_dict(sd)
    agent.eval()
    print(f"loaded {args.checkpoint}; START={S.START}, TARGET={S.TARGET}, "
          f"MD_STEPS_PER_ACTION={MD_STEPS_PER_ACTION}")

    env = Env2D(rng=np.random.default_rng(0))
    eps = []
    for i in range(args.n_seeds):
        e = greedy_episode(env, agent, args.seed0 + i)
        eps.append(e)
        rt = e["reaching_md_steps"]
        print(f"  seed {e['seed']:2d}: reached={e['reached']}  "
              f"T={e['n_actions']:2d}  reach_steps={rt}  "
              f"n_biases={len(e['biases'])}  final_d={e['final_dist_to_target']:.2f}")

    reached = [e for e in eps if e["reached"]]
    rts = [e["reaching_md_steps"] for e in reached]
    summary = {
        "checkpoint": args.checkpoint,
        "n_seeds": args.n_seeds,
        "n_reached": len(reached),
        "reached_frac": len(reached) / args.n_seeds,
        "md_steps_per_action": MD_STEPS_PER_ACTION,
        "reaching_md_steps_mean": float(np.mean(rts)) if rts else None,
        "reaching_md_steps_median": float(np.median(rts)) if rts else None,
        "reaching_md_steps_min": int(np.min(rts)) if rts else None,
        "reaching_md_steps_max": int(np.max(rts)) if rts else None,
        "start": [float(S.START[0]), float(S.START[1])],
        "target": [float(S.TARGET[0]), float(S.TARGET[1])],
        "target_radius": float(S.TARGET_RADIUS),
        "episodes": eps,
    }
    with open(args.out, "w") as f:
        json.dump(summary, f)
    print(f"\n[done] reached {len(reached)}/{args.n_seeds}; "
          f"median reach = {summary['reaching_md_steps_median']} MD steps")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

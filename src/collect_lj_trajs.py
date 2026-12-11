"""Collect per-frame trajectories from multiple policies for the LJ pathway audit.

Three policies:
  hand     : the hand rule (place Gaussian behind particle)
  bc       : a trained Transformer agent loaded from a checkpoint
  unbiased : no bias action ever (amp=0)  → reference dynamics

Saves per-trajectory (cv, feat, V_applied, time, policy_label) to an NPZ.

Usage:
  python collect_lj_trajs.py --n-per-policy 8 --out lj_trajs.npz \
                              --bc-checkpoint results_lj/transformer_dham_amp/agent.pt
"""
import argparse, time, pickle, os
import numpy as np
import torch

from env_lj import (LJ13Env, MAX_ACTIONS_PER_EPISODE, ACTION_LOW, ACTION_HIGH,
                    ACTION_DIM, STATE_DIM, PROPAGATION_STEPS, LOG_FRAME_INTERVAL,
                    TARGET_RMSD_NM, DT_PS)
from agents import TransformerAgent
from hand_policy_lj import real_to_norm
from train import agent_mu

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def roll_one(env, policy_fn, rng):
    """policy_fn(env, t) -> normalized 3-D action OR None for unbiased pass."""
    env.reset()
    info = {"reached": False}
    for t in range(MAX_ACTIONS_PER_EPISODE):
        a = policy_fn(env, t, rng)
        if a is None:
            a = np.array([-1.0, 0.0, 0.0], dtype=np.float32)   # near-zero amp
        _, r, done, info = env.step(a)
        if done:
            break
    return {
        "cv":   np.asarray(env.frame_rmsd, dtype=np.float32),
        "feat": np.asarray(env.frame_Rg,   dtype=np.float32),
        "V":    np.asarray(env.frame_V,    dtype=np.float32),
        "reached": bool(info.get("reached", False)),
        "final_cv": float(env.current_rmsd),
    }


# ---------- policy callables ----------
def hand_policy_callable(env, t, rng):
    amp    = float(np.clip(1.3 + 0.15 * rng.standard_normal(), 0.3, 1.5))
    sigma  = float(np.clip(0.40 + 0.05 * rng.standard_normal(), 0.20, 0.50))
    offset = float(np.clip(0.4 + 0.10 * rng.standard_normal(), -0.8, 0.8))
    return real_to_norm(amp, sigma, offset)


def unbiased_callable(env, t, rng):
    return None   # interpreted as amp=ACTION_LOW (min), effectively no bias


def make_bc_callable(checkpoint_path):
    agent = TransformerAgent(STATE_DIM, ACTION_DIM,
                              max_seq_len=MAX_ACTIONS_PER_EPISODE + 1).to(DEVICE)
    agent.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE, weights_only=True))
    agent.eval()
    # state vars persisted across calls within one episode
    states = []
    prev_acts = []
    prev_rews = []
    last_action = np.zeros(ACTION_DIM, dtype=np.float32)

    def reset_state():
        nonlocal last_action
        states.clear(); prev_acts.clear(); prev_rews.clear()
        last_action = np.zeros(ACTION_DIM, dtype=np.float32)

    def callable_(env, t, rng):
        nonlocal last_action
        if t == 0:
            reset_state()
        s = env.observe()
        states.append(s)
        prev_acts.append(last_action.copy())
        prev_rews.append([0.0])  # we don't use reward at eval time
        h_s = torch.from_numpy(np.array(states,    dtype=np.float32)).unsqueeze(0).to(DEVICE)
        h_a = torch.from_numpy(np.array(prev_acts, dtype=np.float32)).unsqueeze(0).to(DEVICE)
        h_r = torch.from_numpy(np.array(prev_rews, dtype=np.float32)).unsqueeze(0).to(DEVICE)
        lengths = torch.tensor([t+1], dtype=torch.long, device=DEVICE)
        with torch.no_grad():
            mu = agent_mu(agent, h_s, h_a, h_r, lengths)
        a = mu.cpu().numpy()[0].astype(np.float32)
        a = np.clip(a, -1.0, 1.0)
        last_action = a
        return a
    return callable_


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-policy", type=int, default=8)
    ap.add_argument("--out",          default="lj_trajs.npz")
    ap.add_argument("--bc-checkpoint", default=None,
                    help="Path to a Transformer checkpoint .pt (e.g. results_lj/transformer_dham_amp/agent.pt)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed + 13)
    env = LJ13Env(rng=np.random.default_rng(args.seed))

    policies = [("hand", hand_policy_callable), ("unbiased", unbiased_callable)]
    if args.bc_checkpoint and os.path.exists(args.bc_checkpoint):
        policies.append(("bc", make_bc_callable(args.bc_checkpoint)))
        print(f"[collect] BC checkpoint loaded from {args.bc_checkpoint}")

    trajs = []
    t0 = time.time()
    for label, fn in policies:
        for k in range(args.n_per_policy):
            d = roll_one(env, fn, rng)
            d["policy"] = label
            d["dt_ps"]  = DT_PS * LOG_FRAME_INTERVAL
            trajs.append(d)
            print(f"  [{label}] traj {k+1:2d}/{args.n_per_policy}: "
                  f"n_frames={len(d['cv'])}  final_cv={d['final_cv']:.3f}  "
                  f"reached={d['reached']}  elapsed={time.time()-t0:.0f}s")

    # Save as object array (each entry is a dict)
    np.savez_compressed(args.out, trajs=np.asarray(trajs, dtype=object))
    n_hand = sum(1 for t in trajs if t["policy"] == "hand")
    n_unb  = sum(1 for t in trajs if t["policy"] == "unbiased")
    n_bc   = sum(1 for t in trajs if t["policy"] == "bc")
    print(f"\nSaved {len(trajs)} trajs to {args.out}  (hand={n_hand}, unbiased={n_unb}, bc={n_bc})")


if __name__ == "__main__":
    main()

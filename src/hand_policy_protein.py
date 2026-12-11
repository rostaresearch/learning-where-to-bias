"""
Hand policy for the protein env — the upper-bound control.

Always places a Gaussian bias BEHIND the particle along CV1 (i.e., at smaller
|q| = closer to Mg) so the repulsive Gaussian pushes the particle outward
(larger CV1 = closer to unbound state).

Used as both:
  1) the demonstration policy for BC pretraining
  2) the expert oracle for DAgger relabeling
"""
import argparse, time
import numpy as np
from env_protein import (ProteinEnv, ACTION_LOW, ACTION_HIGH, TARGET_A, TARGET_RADIUS_A,
                          MAX_ACTIONS_PER_EPISODE, START_CV1_A)


def real_to_norm(amp, sigma, offset):
    a0 = (amp    - ACTION_LOW[0]) / (ACTION_HIGH[0] - ACTION_LOW[0]) * 2 - 1
    a1 = (sigma  - ACTION_LOW[1]) / (ACTION_HIGH[1] - ACTION_LOW[1]) * 2 - 1
    a2 = (offset - ACTION_LOW[2]) / (ACTION_HIGH[2] - ACTION_LOW[2]) * 2 - 1
    return np.clip(np.array([a0, a1, a2], dtype=np.float32), -1.0, 1.0)


def hand_action_norm(cv1_now, amp=5.5, sigma=0.7, offset=-1.0):
    """Stateless hand policy. Inputs are not used (always returns the same shape) — but
    we keep cv1_now for future variants where amp/offset depends on distance to target."""
    return real_to_norm(amp=amp, sigma=sigma, offset=offset)


def run_episodes(env, n_episodes=5, jitter=True, rng=None, log_traj=False):
    """Run n full episodes of the hand policy. Returns list of episode dicts."""
    if rng is None:
        rng = np.random.default_rng(0)
    out = []
    for ep in range(1, n_episodes + 1):
        env.reset()
        states = [env.observe()]
        actions = []
        rewards = []
        cv1_trace = [env.current_cv1]
        t0 = time.time()
        for t in range(MAX_ACTIONS_PER_EPISODE):
            if jitter:
                amp    = float(np.clip(5.0 + 0.5 * rng.standard_normal(), 1.0, 6.0))
                sigma  = float(np.clip(0.7 + 0.10 * rng.standard_normal(), 0.3, 1.0))
                offset = float(np.clip(-1.0 + 0.20 * rng.standard_normal(), -1.5, 1.5))
            else:
                amp, sigma, offset = 5.0, 0.7, -1.0
            a_norm = real_to_norm(amp, sigma, offset)
            s, r, done, info = env.step(a_norm)
            states.append(s)
            actions.append(a_norm)
            rewards.append(r)
            cv1_trace.append(info["cv1_after"])
            if done:
                break
        dt = time.time() - t0
        reached = info["reached"]
        out.append({
            "states":  np.array(states[:-1], dtype=np.float32),
            "actions": np.array(actions, dtype=np.float32),
            "rewards": np.array(rewards, dtype=np.float32),
            "cv1_trace": np.array(cv1_trace, dtype=np.float32),
            "reached": bool(reached),
            "n_actions": len(actions),
            "wall_s": dt,
        })
        cv1_str = " -> ".join(f"{c:.2f}" for c in cv1_trace[:6])
        if len(cv1_trace) > 6:
            cv1_str += f" ... -> {cv1_trace[-1]:.2f}"
        print(f"ep {ep:2d}: T={len(actions):2d}  CV1: {cv1_str}  "
              f"reached={reached}  final={cv1_trace[-1]:.2f}A  "
              f"wall={dt:.1f}s")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--jitter", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    env = ProteinEnv(rng=np.random.default_rng(args.seed))
    eps = run_episodes(env, n_episodes=args.episodes,
                        jitter=bool(args.jitter),
                        rng=np.random.default_rng(args.seed + 11))
    n_reached = sum(int(e["reached"]) for e in eps)
    cv1_finals = [e["cv1_trace"][-1] for e in eps]
    print(f"\nSummary: reached {n_reached}/{len(eps)}  mean final CV1 = {np.mean(cv1_finals):.2f} A")

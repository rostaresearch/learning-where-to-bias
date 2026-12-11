"""Hand policy for LJ13: place repulsive Gaussian behind current position
on the RMSD-to-B axis (= LARGER RMSD), so the bias pushes particle toward smaller RMSD = basin B.

For BC demo and DAgger expert."""
import numpy as np
from env_lj import ACTION_LOW, ACTION_HIGH


def real_to_norm(amp, sigma, offset):
    a0 = (amp    - ACTION_LOW[0]) / (ACTION_HIGH[0] - ACTION_LOW[0]) * 2 - 1
    a1 = (sigma  - ACTION_LOW[1]) / (ACTION_HIGH[1] - ACTION_LOW[1]) * 2 - 1
    a2 = (offset - ACTION_LOW[2]) / (ACTION_HIGH[2] - ACTION_LOW[2]) * 2 - 1
    return np.clip(np.array([a0, a1, a2], dtype=np.float32), -1.0, 1.0)


def hand_action_norm(rmsd_now, amp=1.3, sigma=0.40, offset=+0.4):
    """offset > 0 → bias center at LARGER RMSD than current particle → pushes
    particle to SMALLER RMSD = toward basin B (target).
    amp matched to the lab's DHAM hill_max_amp=1.5 kJ/mol (~6.5 kT) for fair comparison."""
    return real_to_norm(amp=amp, sigma=sigma, offset=offset)


if __name__ == "__main__":
    import argparse, time
    from env_lj import LJ13Env, MAX_ACTIONS_PER_EPISODE, TARGET_RMSD_NM
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--jitter", type=int, default=1)
    args = p.parse_args()

    env = LJ13Env(rng=np.random.default_rng(args.seed))
    rng = np.random.default_rng(args.seed + 11)
    n_reached = 0
    for ep in range(1, args.episodes + 1):
        env.reset()
        rmsd_trace = [env.current_rmsd]
        t0 = time.time()
        for t in range(MAX_ACTIONS_PER_EPISODE):
            if args.jitter:
                amp    = float(np.clip(1.3 + 0.15 * rng.standard_normal(), 0.3, 1.5))
                sigma  = float(np.clip(0.40 + 0.05 * rng.standard_normal(), 0.20, 0.50))
                offset = float(np.clip(0.4 + 0.10 * rng.standard_normal(), -0.8, 0.8))
            else:
                amp, sigma, offset = 1.3, 0.40, 0.4
            a = real_to_norm(amp, sigma, offset)
            _, r, done, info = env.step(a)
            rmsd_trace.append(env.current_rmsd)
            if done:
                break
        reached = info["reached"]
        n_reached += int(reached)
        dt = time.time() - t0
        rs = " -> ".join(f"{r:.3f}" for r in rmsd_trace[:6])
        if len(rmsd_trace) > 6:
            rs += f" ... -> {rmsd_trace[-1]:.3f}"
        print(f"ep {ep:2d}: T={len(rmsd_trace)-1:2d}  RMSD: {rs}  "
              f"reached={reached} (target<{TARGET_RMSD_NM})  "
              f"wall={dt:.1f}s")
    print(f"\nSummary: {n_reached}/{args.episodes} reached basin B")

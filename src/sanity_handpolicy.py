"""
Sanity check: hardcoded "place bias directly behind the particle (opposite
from target)" policy. If this can't reach the target, the env is unsolvable
as configured and the failure of both PPO agents is an env issue, not a
learning issue.

Usage:
  python sanity_handpolicy.py [--episodes 20] [--amp 12] [--sigma 0.6]
"""
import argparse
import numpy as np
from env import Env2D, ACTION_LOW, ACTION_HIGH, ACTION_DIM
import surface as S


def hand_action(env, amp_kj=12.0, sigma=0.6, offset=0.6):
    """Place bias `offset` nm behind particle, on the line from target to particle."""
    p = env.pos
    t = S.TARGET
    direction = p - t  # vector from target to particle
    d = np.linalg.norm(direction)
    if d < 1e-3:
        unit = np.array([1.0, 0.0])
    else:
        unit = direction / d
    # bias position = particle + offset * unit (further from target)
    bx, by = p + offset * unit
    # clip to box
    bx = float(np.clip(bx, S.BOX_LOW, S.BOX_HIGH))
    by = float(np.clip(by, S.BOX_LOW, S.BOX_HIGH))
    return np.array([bx, by, amp_kj, np.log(sigma)], dtype=np.float32)


def run(episodes=20, amp=12.0, sigma=0.6, offset=0.6):
    rng = np.random.default_rng(0)
    env = Env2D(rng=rng)
    successes = 0
    final_ds = []
    for ep in range(1, episodes + 1):
        env.reset()
        ep_rewards = 0.0
        for t in range(30):
            a = hand_action(env, amp_kj=amp, sigma=sigma, offset=offset)
            _, r, done, info = env.step(a)
            ep_rewards += r
            if done:
                break
        success = info["reached"]
        successes += int(success)
        d = env.distance_to_target()
        final_ds.append(d)
        print(f"  ep {ep:2d}: T={t+1:2d}  R={ep_rewards:+7.2f}  final_d={d:.3f}  reached={success}")
    print(f"\nSUMMARY: success={successes}/{episodes}  mean_final_d={np.mean(final_ds):.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--amp",     type=float, default=12.0)
    parser.add_argument("--sigma",   type=float, default=0.6)
    parser.add_argument("--offset",  type=float, default=0.6)
    args = parser.parse_args()
    run(args.episodes, args.amp, args.sigma, args.offset)

"""Hand policy for multi-CV Fisher Ras env. Push collective CV down to 0."""
import numpy as np
from env_ras_multicv import ACTION_LOW, ACTION_HIGH


def real_to_norm(amp, sigma, offset):
    a0 = (amp    - ACTION_LOW[0]) / (ACTION_HIGH[0] - ACTION_LOW[0]) * 2 - 1
    a1 = (sigma  - ACTION_LOW[1]) / (ACTION_HIGH[1] - ACTION_LOW[1]) * 2 - 1
    a2 = (offset - ACTION_LOW[2]) / (ACTION_HIGH[2] - ACTION_LOW[2]) * 2 - 1
    return np.clip(np.array([a0, a1, a2], dtype=np.float32), -1.0, 1.0)


def hand_action_norm(cv_now, amp=35.0, sigma=4.0, offset=+4.0):
    """offset > 0 → bias center placed BEHIND particle on the collective CV axis
    (at LARGER CV) → repulsive Gaussian pushes the system toward SMALLER CV
    (i.e., toward GDP-target distances).  Higher amp than R68-E37 case because
    the collective CV spans ~30 Å with 15 contributing distances — each
    distance only feels a ~1/15 share of the bias force."""
    return real_to_norm(amp=amp, sigma=sigma, offset=offset)


if __name__ == "__main__":
    import argparse, time
    from env_ras_multicv import (RasMultiCVEnv, MAX_ACTIONS_PER_EPISODE,
                                  TARGET_CV_A, TARGET_RADIUS_A)
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--jitter",   type=int, default=1)
    p.add_argument("--seed",     type=int, default=0)
    args = p.parse_args()

    env = RasMultiCVEnv(rng=np.random.default_rng(args.seed))
    rng = np.random.default_rng(args.seed + 13)
    n_reached = 0
    for ep in range(1, args.episodes + 1):
        env.reset()
        cv_trace = [env.current_cv]
        t0 = time.time()
        for t in range(MAX_ACTIONS_PER_EPISODE):
            if args.jitter:
                amp    = float(np.clip(35.0 + 3.0 * rng.standard_normal(), 2.0, 50.0))
                sigma  = float(np.clip(4.0 + 0.4 * rng.standard_normal(), 0.7, 6.0))
                offset = float(np.clip(4.0 + 0.5 * rng.standard_normal(), -3.0, 8.0))
            else:
                amp, sigma, offset = 35.0, 4.0, 4.0
            a = real_to_norm(amp, sigma, offset)
            _, r, done, info = env.step(a)
            cv_trace.append(env.current_cv)
            if done: break
        reached = info["reached"]
        n_reached += int(reached)
        dt = time.time() - t0
        cv_str = " -> ".join(f"{c:.1f}" for c in cv_trace[:6])
        if len(cv_trace) > 6:
            cv_str += f" ... -> {cv_trace[-1]:.1f}"
        print(f"ep {ep}: T={len(cv_trace)-1}  CV: {cv_str}  reached={reached} "
              f"(target<{TARGET_CV_A+TARGET_RADIUS_A:.1f})  wall={dt:.0f}s")
    print(f"\nSummary: {n_reached}/{args.episodes} reached")

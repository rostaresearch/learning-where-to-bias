"""Quick benchmark of the protein env: init, reset, two steps with a hand-policy action."""
import time
import numpy as np
from env_protein import ProteinEnv, ACTION_LOW, ACTION_HIGH


def real_to_norm(amp, sigma, offset):
    a0 = (amp    - ACTION_LOW[0]) / (ACTION_HIGH[0] - ACTION_LOW[0]) * 2 - 1
    a1 = (sigma  - ACTION_LOW[1]) / (ACTION_HIGH[1] - ACTION_LOW[1]) * 2 - 1
    a2 = (offset - ACTION_LOW[2]) / (ACTION_HIGH[2] - ACTION_LOW[2]) * 2 - 1
    return np.array([a0, a1, a2], dtype=np.float32)


if __name__ == "__main__":
    print("--- env init ---")
    t0 = time.time()
    env = ProteinEnv()
    print(f"init: {time.time()-t0:.1f}s")

    print("--- reset ---")
    t0 = time.time()
    s = env.reset()
    print(f"reset: {time.time()-t0:.2f}s   state={s}")

    # hand-rule action: amp=3 kcal/mol, sigma=0.6, offset=-0.6 (bias placed BEHIND particle)
    a = real_to_norm(amp=3.0, sigma=0.6, offset=-0.6)
    print(f"action_norm={a}")

    for i in range(1, 4):
        t0 = time.time()
        s, r, d, info = env.step(a)
        dt = time.time() - t0
        cv1b = info["cv1_before"]
        cv1a = info["cv1_after"]
        print(f"step {i}: {dt:.2f}s   reward={r:+.2f}   "
              f"cv1: {cv1b:.2f} -> {cv1a:.2f} A   "
              f"reached={info['reached']}")
        if d:
            break
    print("done.")

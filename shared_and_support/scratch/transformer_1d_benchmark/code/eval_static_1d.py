"""
Empirical env reaching times for the STATIC reference biases, in the SAME 1D env
units as the Transformer policies (env_1d integrator: mass 12, friction 1, dt 2 fs).

A static bias V(x) = -c * F_fes(x) cancels a fraction c of the FES, so the total
force is  wall_F(x) + (1-c)*fes_F(x)  (walls always kept).  c=0 unbiased,
c=0.5/0.75 metadynamics-like, c=1 the MFPT-optimal free-diffusion limit.

Reaching time is measured HONESTLY: run each seed until it reaches TARGET or hits
the step cap; report reach rate and a restart-MFPT that charges for the failures
  MFPT = mean_reached + (1-p)/p * cap .

Pure numpy (no torch). Usage: python eval_static_1d.py [n_seeds] [cap_steps]
"""
import sys, json
import numpy as np
import surface_1d as S

DT_PS = 0.002
FRICTION = 1.0
KT = 8.31446261815324e-3 * 300.0
MASS = 12.0


def run_seed(c, seed, cap_steps):
    rng = np.random.default_rng(70_000 + seed)
    x = float(S.START + 0.05 * rng.standard_normal())
    v = 0.0
    sig_v = np.sqrt(2.0 * FRICTION * KT * DT_PS / MASS)
    for step in range(1, cap_steps + 1):
        F = S.wall_F(x) + (1.0 - c) * S.fes_F(x)
        v += (F / MASS) * DT_PS - FRICTION * v * DT_PS + sig_v * rng.standard_normal()
        x += v * DT_PS
        if abs(x - S.TARGET) < S.TARGET_RADIUS:
            return True, step
    return False, cap_steps


def eval_c(c, n_seeds, cap_steps):
    reached_steps = []
    n_reach = 0
    for s in range(n_seeds):
        ok, steps = run_seed(c, s, cap_steps)
        if ok:
            n_reach += 1
            reached_steps.append(steps)
    p = n_reach / n_seeds
    if p == 0:
        return {"c": c, "reach_rate": 0.0, "n_reached": 0, "mfpt": None,
                "note": f">{cap_steps} (no reach)"}
    mean_reached = float(np.mean(reached_steps))
    mfpt = mean_reached if p == 1.0 else mean_reached + (1 - p) / p * cap_steps
    return {"c": c, "reach_rate": p, "n_reached": n_reach,
            "mean_reached": mean_reached,
            "median_reached": float(np.median(reached_steps)),
            "restart_mfpt": mfpt}


def main():
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    cap = int(sys.argv[2]) if len(sys.argv) > 2 else 2_000_000
    print(f"static-bias env reaching times  (n_seeds={n_seeds}, cap={cap} steps)")
    print(f"{'label':>10} {'c':>4} {'reach':>6} {'mean':>10} {'median':>10} {'restart_MFPT':>14}")
    rows = []
    for c, label in [(0.0, "unbiased"), (0.5, "metaD.5"), (0.75, "metaD.75"), (1.0, "MFPT-opt")]:
        r = eval_c(c, n_seeds, cap)
        rows.append({"label": label, **r})
        mfpt = r.get("restart_mfpt")
        mfpt_s = f"{mfpt:,.0f}" if mfpt is not None else r.get("note", "n/a")
        mr = r.get("mean_reached"); md = r.get("median_reached")
        print(f"{label:>10} {c:>4.2f} {r['reach_rate']:>6.2f} "
              f"{(f'{mr:,.0f}' if mr else '-'):>10} {(f'{md:,.0f}' if md else '-'):>10} {mfpt_s:>14}")
    json.dump(rows, open("static_1d_reaching.json", "w"), indent=2)
    print("\nwrote static_1d_reaching.json")


if __name__ == "__main__":
    main()

"""1D reaching-time (MFPT) analysis for the Transformer adaptive-biasing policy.

In 1D there is no pathway to preserve (a single reaction coordinate), so the only
faithfulness question is REACHING TIME. We put every method on a common, integrator-
independent footing: the mean-first-passage time on a discretised overdamped
generator built from the SAME 1D FES (surface_1d.py), exactly the DHAM1D manuscript
machinery (util.create_K_1D style, reversible nearest-neighbour, kT=2.494 kJ/mol).

  speedup = MFPT_unbiased(START->TARGET) / MFPT_biased

For a policy episode we take the deposited Gaussians = its bias landscape V(x),
rebuild the generator on F0+V, and recompute the absorbing MFPT from START to the
TARGET region. We also report the metadynamics family V=-c*F0 and the MFPT-optimal
limit V=-F0 (c=1) as references, to reproduce the manuscript ordering
unbiased >> metaD > MFPT-opt.

Pure numpy/scipy; run locally.  Usage: python pareto_1d.py [eval_json]
"""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import surface_1d as S

KBT = 8.31446261815324e-3 * 300.0     # 2.494 kJ/mol (matches env / manuscript)
N = 400                                # grid points across the domain
DIFFUSION = 1.0                        # sets the time unit dx^2/D; cancels in speedup


def grid():
    xs = np.linspace(0.3, S.BOX_HIGH + 0.7, N)   # inside the walls (x~0.3..6.98)
    F0 = np.array([S.background_U(float(x)) for x in xs])
    return xs, F0


def absorbing_mfpt(xs, F, start_x, target_x, target_radius):
    """MFPT from the start grid state to the absorbing TARGET region, on a
    reversible nearest-neighbour overdamped generator built from F (kJ/mol)."""
    dx = xs[1] - xs[0]
    n = len(xs)
    pref = DIFFUSION / (dx * dx)
    # off-diagonal rates q(i->i+1), q(i->i-1)
    up = np.zeros(n); dn = np.zeros(n)
    dF = np.diff(F)
    up[:-1] = pref * np.exp(-dF / (2.0 * KBT))          # i -> i+1
    dn[1:]  = pref * np.exp(+dF / (2.0 * KBT))          # i -> i-1
    absorbing = np.abs(xs - target_x) <= target_radius
    keep = ~absorbing
    idx = np.where(keep)[0]
    pos = {g: k for k, g in enumerate(idx)}
    m = len(idx)
    # Build Q restricted to keep-states (row generator), solve (-Q_kk) t = 1
    from scipy.sparse import lil_matrix
    from scipy.sparse.linalg import spsolve
    Q = lil_matrix((m, m))
    for k, i in enumerate(idx):
        diag = 0.0
        if i + 1 < n:
            diag += up[i]
            if keep[i + 1]:
                Q[k, pos[i + 1]] += up[i]
        if i - 1 >= 0:
            diag += dn[i]
            if keep[i - 1]:
                Q[k, pos[i - 1]] += dn[i]
        Q[k, k] -= diag
    t = spsolve((-Q).tocsr(), np.ones(m))
    si = int(np.argmin(np.abs(xs - start_x)))
    return float(t[pos[si]])


def episode_bias_V(xs, biases):
    """env biases = [(x0, amp_kJ, sigma), ...] -> V(x) on the grid (kJ/mol)."""
    V = np.zeros_like(xs)
    for (x0, amp, sig) in biases:
        V += amp * np.exp(-((xs - x0) ** 2) / (2.0 * sig * sig))
    return V


def main():
    xs, F0 = grid()
    mfpt0 = absorbing_mfpt(xs, F0, S.START, S.TARGET, S.TARGET_RADIUS)
    print(f"grid N={N}, kBT={KBT:.3f} kJ/mol, START={S.START} TARGET={S.TARGET} r={S.TARGET_RADIUS}")
    print(f"unbiased MFPT(START->TARGET) = {mfpt0:.4g} (time units dx^2/D)\n")

    # ---- reference families: metaD V=-c*F0, MFPT-opt = c=1 ----
    print("  reference   c       speedup")
    for c in [0.25, 0.5, 0.75, 1.0]:
        mb = absorbing_mfpt(xs, F0 - c * (F0 - F0.min()), S.START, S.TARGET, S.TARGET_RADIUS)
        tag = "MFPT-opt" if c == 1.0 else "metaD"
        print(f"  {tag:9s} {c:4.2f}   {mfpt0/mb:10.3g}")
    print()

    if len(sys.argv) < 2:
        print("(no eval json given; reference-only run)")
        return

    in_json = sys.argv[1]
    data = json.load(open(in_json))
    eps = [e for e in data["episodes"] if e["reached"]]
    print(f"input: {in_json}\n{len(eps)} reached episodes (of {data['n_seeds']})\n")
    print(f"{'seed':>4} {'reach_steps':>11} {'n_hills':>7} {'speedup':>11}")
    speedups = []
    for e in eps:
        V = episode_bias_V(xs, e["biases"])
        mb = absorbing_mfpt(xs, F0 + V, S.START, S.TARGET, S.TARGET_RADIUS)
        sp = mfpt0 / mb
        speedups.append(sp)
        print(f"{e['seed']:>4} {e['reaching_md_steps']:>11} {len(e['biases']):>7} {sp:>11.3g}")
    speedups = np.array(speedups)
    rt = np.array([e["reaching_md_steps"] for e in eps], float)
    print(f"\n=== 1D Transformer summary (n={len(eps)} reached of {data['n_seeds']}) ===")
    print(f"  reach rate    : {len(eps)}/{data['n_seeds']} = {len(eps)/data['n_seeds']:.2f}")
    print(f"  reaching time : median {np.median(rt):.0f}  [{rt.min():.0f}, {rt.max():.0f}] MD steps")
    print(f"  speedup       : median {np.median(speedups):.3g}  (geomean {np.exp(np.mean(np.log(speedups))):.3g})")

    summary = {
        "grid_N": N, "kBT_kJ": KBT, "unbiased_mfpt": mfpt0,
        "start": S.START, "target": S.TARGET, "target_radius": S.TARGET_RADIUS,
        "n_reached": len(eps), "n_seeds": data["n_seeds"],
        "reach_rate": len(eps) / data["n_seeds"],
        "reaching_md_steps_median": float(np.median(rt)),
        "reaching_md_steps_range": [float(rt.min()), float(rt.max())],
        "speedup_median": float(np.median(speedups)),
        "speedup_geomean": float(np.exp(np.mean(np.log(speedups)))),
        "per_episode": [{"seed": e["seed"], "reach_steps": e["reaching_md_steps"],
                         "n_hills": len(e["biases"]), "speedup": float(s)}
                        for e, s in zip(eps, speedups)],
    }
    base = os.path.splitext(os.path.basename(in_json))[0]
    out = os.path.join(HERE, f"pareto_1d_{base}_summary.json")
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()

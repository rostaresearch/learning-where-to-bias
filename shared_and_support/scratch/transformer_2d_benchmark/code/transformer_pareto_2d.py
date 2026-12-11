"""Place the Transformer's learned 2D bias on the DHAM2D acceleration-vs-
distortion Pareto front, using the manuscript's exact metrics.

- Build the unbiased rate matrix K from surface.py's 9-well FES (same units,
  kBT = R*300 = 2.494 kJ/mol), exactly as pareto_distortion_2d._build_K_from_fes.
- For each greedy episode (eval_transformer_2d.json), take the deposited
  Gaussians = the learned bias landscape, and compute:
    speedup = MFPT_unbiased / MFPT_bias
    Omega_J (reactive-current overlap, 1=same route)
    D_edge  (current-weighted edge-rate distortion, 0=untouched)
    rho_q   (Spearman committor correlation, 1=same progress coordinate)
- Compare to the JCTC MFPT-optimal benchmark (Omega_J=0.67, D_edge=0.35).

Pure numpy/scipy; run locally.
"""
import os, sys, json
import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                                   # surface.py
import surface as S
import pareto_distortion_2d as P

KBT = 8.31446261815324e-3 * 300.0                          # 2.494 kJ/mol (env.py KT)
N = 40                                                     # grid resolution (eig cost ~N^3)


def build_K():
    xs = np.linspace(S.BOX_LOW, S.BOX_HIGH, N)
    X, Y = np.meshgrid(xs, xs)                             # X[iy,ix]=xs[ix]
    F = np.zeros((N, N))
    for iy in range(N):
        for ix in range(N):
            F[iy, ix] = S.background_U(float(xs[ix]), float(xs[iy]))
    F = F - F.min()
    K = P._build_K_from_fes(F, KBT)
    def idx(xv, yv):
        col = int(np.argmin(np.abs(xs - xv)))
        row = int(np.argmin(np.abs(xs - yv)))
        return row * N + col
    A = idx(S.START[0], S.START[1])
    B = idx(S.TARGET[0], S.TARGET[1])
    return K, X, Y, A, B


def episode_params(biases):
    """env.biases = [(x0,y0,amp_kJ,sigma), ...] -> flat [A(n),x0(n),y0(n),sx(n),sy(n)]."""
    b = np.asarray(biases, float)
    if b.size == 0:
        return None
    A = b[:, 2]; x0 = b[:, 0]; y0 = b[:, 1]; sx = b[:, 3]; sy = b[:, 3]
    return np.concatenate([A, x0, y0, sx, sy])


def main():
    K, X, Y, A, B = build_K()
    peq0 = P.stationary_from_K(K)
    ref = P.analyze_model(K, peq0, A, B)
    print(f"grid N={N}, states={N*N}, kBT={KBT:.3f} kJ/mol")
    print(f"unbiased MFPT(A->B) = {ref['mfpt']:.4g} (rate-matrix time units)\n")

    in_json = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "eval_transformer_2d.json")
    data = json.load(open(in_json))
    print(f"input: {in_json}")
    eps = [e for e in data["episodes"] if e["reached"]]
    print(f"{len(eps)} reached episodes (of {data['n_seeds']})\n")

    rows = []
    print(f"{'seed':>4} {'reach_steps':>11} {'speedup':>10} {'Omega_J':>8} {'D_edge':>7} {'rho_q':>6}")
    for e in eps:
        pars = episode_params(e["biases"])
        if pars is None:
            continue
        V = P.total_bias_2d(X, Y, pars)
        Kb = P.bias_K(K, V, KBT)
        peqb = P.stationary_from_K(Kb)
        mb = P.analyze_model(Kb, peqb, A, B)
        if not np.isfinite(mb["mfpt"]) or mb["mfpt"] <= 0:
            continue
        speedup = ref["mfpt"] / mb["mfpt"]
        oJ = P.omega_J(ref["F"], mb["F"])
        De = P.d_edge(ref["F"], ref["L"], mb["L"])
        rho = float(spearmanr(ref["q"], mb["q"]).correlation)
        rows.append((e["seed"], e["reaching_md_steps"], speedup, oJ, De, rho))
        print(f"{e['seed']:>4} {e['reaching_md_steps']:>11} {speedup:>10.3g} {oJ:>8.3f} {De:>7.3f} {rho:>6.3f}")

    R = np.array([[r[2], r[3], r[4], r[5]] for r in rows])
    rt = np.array([r[1] for r in rows], float)
    print("\n=== Transformer summary (n=%d reached) ===" % len(rows))
    print(f"  reaching time : median {np.median(rt):.0f}  [{rt.min():.0f}, {rt.max():.0f}] MD steps")
    print(f"  speedup       : median {np.median(R[:,0]):.3g}  (geomean {np.exp(np.mean(np.log(R[:,0]))):.3g})")
    print(f"  Omega_J       : {R[:,1].mean():.3f} +/- {R[:,1].std():.3f}")
    print(f"  D_edge        : {R[:,2].mean():.3f} +/- {R[:,2].std():.3f}")
    print(f"  rho_committor : {R[:,3].mean():.3f} +/- {R[:,3].std():.3f}")
    print("\n  JCTC MFPT-optimal benchmark:  Omega_J=0.67  D_edge=0.35  speedup~2.4e4")
    print("  (Omega_J higher = better route preservation; D_edge lower = better)")

    summary = {
        "grid_N": N, "kBT_kJ": KBT, "unbiased_mfpt": ref["mfpt"],
        "n_reached": len(rows),
        "reaching_md_steps_median": float(np.median(rt)),
        "speedup_median": float(np.median(R[:, 0])),
        "omega_J_mean": float(R[:, 1].mean()), "omega_J_std": float(R[:, 1].std()),
        "d_edge_mean": float(R[:, 2].mean()), "d_edge_std": float(R[:, 2].std()),
        "rho_committor_mean": float(R[:, 3].mean()),
        "jctc_benchmark": {"omega_J": 0.67, "d_edge": 0.35, "speedup": 2.4e4},
        "per_episode": [{"seed": r[0], "reach_steps": r[1], "speedup": r[2],
                          "omega_J": r[3], "d_edge": r[4], "rho_q": r[5]} for r in rows],
    }
    with open(os.path.join(HERE, "transformer_pareto_2d_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\nwrote transformer_pareto_2d_summary.json")


if __name__ == "__main__":
    main()

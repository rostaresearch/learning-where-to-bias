"""Place (idealized) metadynamics on the same 2D Pareto axes as the Transformer
and the MFPT-optimal bias.

Metadynamics fills the free-energy landscape: at convergence its bias is
V_metaD = -F (flattening the effective surface; a constant shift is irrelevant
to bias_K, which depends only on dV). Partial convergence / well-tempered
factor is V = -c*F for c in (0,1]. We trace the metaD family for
c in {0.25, 0.5, 0.75, 1.0} and report Omega_J / D_edge / speedup, using the
SAME reference K (surface.py FES) and the SAME metrics as transformer_pareto_2d.
"""
import os, sys, json
import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import surface as S
import pareto_distortion_2d as P

KBT = 8.31446261815324e-3 * 300.0
N = 40


def build():
    xs = np.linspace(S.BOX_LOW, S.BOX_HIGH, N)
    X, Y = np.meshgrid(xs, xs)
    F = np.zeros((N, N))
    for iy in range(N):
        for ix in range(N):
            F[iy, ix] = S.background_U(float(xs[ix]), float(xs[iy]))
    F = F - F.min()
    K = P._build_K_from_fes(F, KBT)
    col = int(np.argmin(np.abs(xs - S.START[0]))); row = int(np.argmin(np.abs(xs - S.START[1])))
    A = row * N + col
    col = int(np.argmin(np.abs(xs - S.TARGET[0]))); row = int(np.argmin(np.abs(xs - S.TARGET[1])))
    B = row * N + col
    return K, F, A, B


def main():
    K, F, A, B = build()
    ref = P.analyze_model(K, P.stationary_from_K(K), A, B)
    print(f"grid N={N}, unbiased MFPT={ref['mfpt']:.4g}\n")
    Vfull = -(F - F.min())                      # metaD converged bias (= -F, up to const)
    print(f"{'metaD (V=-c*F)':>16} {'speedup':>10} {'Omega_J':>8} {'D_edge':>7} {'rho_q':>6}")
    rows = []
    for c in (0.25, 0.5, 0.75, 1.0):
        V = c * Vfull
        Kb = P.bias_K(K, V, KBT)
        mb = P.analyze_model(Kb, P.stationary_from_K(Kb), A, B)
        sp = ref["mfpt"] / mb["mfpt"] if mb["mfpt"] > 0 else np.nan
        oJ = P.omega_J(ref["F"], mb["F"])
        De = P.d_edge(ref["F"], ref["L"], mb["L"])
        rho = float(spearmanr(ref["q"], mb["q"]).correlation)
        rows.append({"c": c, "speedup": sp, "omega_J": oJ, "d_edge": De, "rho_q": rho})
        print(f"{('c=%.2f' % c):>16} {sp:>10.3g} {oJ:>8.3f} {De:>7.3f} {rho:>6.3f}")
    with open(os.path.join(HERE, "metad_pareto_2d_summary.json"), "w") as f:
        json.dump({"grid_N": N, "unbiased_mfpt": ref["mfpt"], "metaD_family": rows}, f, indent=2)
    print("\nwrote metad_pareto_2d_summary.json")


if __name__ == "__main__":
    main()

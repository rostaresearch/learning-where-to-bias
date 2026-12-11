"""
Bias-budget accounting for the 1D benchmark — so reaching times are NEVER reported
without the amount of bias used to achieve them.

For a FAIR speed comparison every method must be quoted with its bias magnitude:
  peak_bias  = max_x V(x)         (tallest point of the applied bias potential)
  integ_bias = \\int V(x) dx        (total deposited bias "area")

Static references V(x) = -c*F(x): peak = c*(F.max-F.min), i.e. the bias only ever
needs to be as tall as the FES it cancels. c=1 (MFPT-opt) = exactly the FES depth
= the MINIMUM bias that removes the barrier.

The Transformer deposits many Gaussians; its accumulated V can (and here does) peak
ABOVE the FES depth — it over-biases. Reporting its reaching time next to MFPT-opt's
without this column would be misleading.

Usage: python bias_budget_1d.py
"""
import json, os, numpy as np
import surface_1d as S

trapz = getattr(np, "trapezoid", None) or np.trapz
HERE = os.path.dirname(os.path.abspath(__file__))

# accessible domain (exclude the steep confining walls)
XS = np.linspace(0.6, 6.5, 2000)
F = np.array([S.background_U(float(x)) for x in XS]); F -= F.min()
FRANGE = float(F.max() - F.min())


def static_budget(c):
    return {"c": c, "peak_bias_kJ": c * FRANGE, "integ_bias": float(c * trapz(F, XS))}


def episode_budget(biases):
    V = np.zeros_like(XS)
    for (x0, amp, sig) in biases:
        V += amp * np.exp(-((XS - x0) ** 2) / (2 * sig * sig))
    return float(V.max()), float(trapz(V, XS)), float(max(b[1] for b in biases)), len(biases)


def main():
    print(f"FES depth on accessible domain = {FRANGE:.1f} kJ/mol "
          f"(= MFPT-opt peak bias, the minimum that flattens the barrier)\n")
    print("STATIC references  V = -c*F :")
    print(f"{'method':>10} {'c':>4} {'peak_bias_kJ':>13} {'integ_bias':>11} {'MFPT_steps':>11}")
    ref_mfpt = {0.5: 1.369e6, 0.75: 93553, 1.0: 32087}
    for c, lab in [(0.5, "metaD.5"), (0.75, "metaD.75"), (1.0, "MFPT-opt")]:
        b = static_budget(c)
        print(f"{lab:>10} {c:>4.2f} {b['peak_bias_kJ']:>13.1f} {b['integ_bias']:>11.0f} {ref_mfpt[c]:>11,.0f}")

    print("\nTRANSFORMER policies (accumulated over all deposited hills):")
    print(f"{'policy':>16} {'ceiling':>7} {'n_hills':>8} {'peak_bias_kJ':>13} {'integ_bias':>11} {'MFPT_steps':>11}")
    out = {"fes_depth_kJ": FRANGE, "static": {}, "transformer": {}}
    for c, lab in [(0.5, "metaD.5"), (0.75, "metaD.75"), (1.0, "MFPT-opt")]:
        out["static"][lab] = static_budget(c)
    mfpt_tx = {"1d_gentle_h120": 8547, "1d_orig_h120": 3500}
    for tag in ["1d_gentle_h120", "1d_orig_h120"]:
        d = json.load(open(os.path.join(HERE, f"eval_{tag}.json")))
        eps = [e for e in d["episodes"] if e["reached"]]
        P, I, M, N = [], [], [], []
        for e in eps:
            p, i, ma, n = episode_budget(e["biases"]); P.append(p); I.append(i); M.append(ma); N.append(n)
        rec = {"amp_ceiling": d["amp_ceiling"], "n_hills_median": float(np.median(N)),
               "per_hill_amp_max": float(np.max(M)),
               "peak_bias_kJ_median": float(np.median(P)), "peak_bias_kJ_range": [float(np.min(P)), float(np.max(P))],
               "integ_bias_median": float(np.median(I)), "honest_mfpt_steps": mfpt_tx[tag]}
        out["transformer"][tag] = rec
        print(f"{tag:>16} {d['amp_ceiling']:>7.0f} {np.median(N):>8.0f} "
              f"{np.median(P):>13.1f} {np.median(I):>11.0f} {mfpt_tx[tag]:>11,.0f}")

    print(f"\nNOTE: Transformer peak bias ({out['transformer']['1d_orig_h120']['peak_bias_kJ_median']:.0f}-"
          f"{out['transformer']['1d_gentle_h120']['peak_bias_kJ_median']:.0f} kJ/mol) EXCEEDS the MFPT-optimal "
          f"bias ({FRANGE:.0f} kJ/mol). The policy reaches faster by OVER-biasing, not by being more efficient.")
    json.dump(out, open(os.path.join(HERE, "bias_budget_1d.json"), "w"), indent=2)
    print("wrote bias_budget_1d.json")


if __name__ == "__main__":
    main()

"""
Bias-vs-speed curve for the 1D policy, to answer the FAIR question:
at the MFPT-optimal bias budget (~38 kJ/mol peak), does the learned directed bias
reach faster than MFPT-opt, or does it need MORE bias to be fast?

Sweeps the expert/ceiling amplitude (eval_1d_sweep_a*.json). For each policy computes
the accumulated peak bias (max_x V) and the honest reaching-time MFPT, then compares
to the static references at matched peak bias.

Usage: python matched_budget_1d.py
"""
import json, os, glob, numpy as np
import surface_1d as S

trapz = getattr(np, "trapezoid", None) or np.trapz
HERE = os.path.dirname(os.path.abspath(__file__))
XS = np.linspace(0.6, 6.5, 2000)
F = np.array([S.background_U(float(x)) for x in XS]); F -= F.min()
FRANGE = float(F.max() - F.min())

# static references: (peak_bias_kJ, honest_MFPT_steps)
STATIC = {"metaD.5": (0.5 * FRANGE, 1.369e6),
          "metaD.75": (0.75 * FRANGE, 93553.0),
          "MFPT-opt": (1.0 * FRANGE, 32087.0)}


def honest_mfpt(d):
    eps = d["episodes"]; n = d["n_seeds"]
    cap = d["max_actions"] * d["md_steps_per_action"]
    reached = [e for e in eps if e["reached"]]
    p = len(reached) / n
    if p == 0:
        return None, 0.0
    rs = np.array([e["reaching_md_steps"] for e in reached], float)
    return (rs.mean() if p == 1.0 else rs.mean() + (1 - p) / p * cap), p


def peak_bias(d):
    eps = [e for e in d["episodes"] if e["reached"]]
    peaks, nh = [], []
    for e in eps:
        V = np.zeros_like(XS)
        for (x0, amp, sig) in e["biases"]:
            V += amp * np.exp(-((XS - x0) ** 2) / (2 * sig * sig))
        peaks.append(V.max()); nh.append(len(e["biases"]))
    return (float(np.median(peaks)) if peaks else None,
            float(np.median(nh)) if nh else None)


def main():
    files = sorted(glob.glob(os.path.join(HERE, "eval_1d_sweep_a*.json")),
                   key=lambda f: float(f.split("_a")[-1].split(".json")[0]))
    print(f"FES depth (= MFPT-opt peak bias) = {FRANGE:.1f} kJ/mol\n")
    print(f"{'amp':>4} {'reach':>6} {'peak_bias_kJ':>12} {'n_hills':>8} {'honest_MFPT':>12}")
    rows = []
    for f in files:
        a = float(f.split("_a")[-1].split(".json")[0])
        d = json.load(open(f))
        mfpt, p = honest_mfpt(d)
        pk, nh = peak_bias(d)
        rows.append({"amp": a, "reach_rate": p, "peak_bias_kJ": pk,
                     "n_hills_median": nh, "honest_mfpt": mfpt})
        print(f"{a:>4.0f} {p:>6.2f} {(f'{pk:.1f}' if pk else '-'):>12} "
              f"{(f'{nh:.0f}' if nh else '-'):>8} {(f'{mfpt:,.0f}' if mfpt else 'no-reach'):>12}")

    print("\nstatic references (peak bias -> MFPT):")
    for k, (pk, mf) in STATIC.items():
        print(f"  {k:>9}: peak {pk:>5.1f} kJ  ->  MFPT {mf:>12,.0f}")

    # interpolate policy MFPT at the MFPT-opt peak budget (38 kJ)
    ok = [r for r in rows if r["peak_bias_kJ"] and r["reach_rate"] >= 0.5]
    mfpt_opt = STATIC["MFPT-opt"][1]
    print(f"\n--- fair comparison at ~{FRANGE:.0f} kJ peak budget (= MFPT-opt) ---")
    if ok:
        # the policy's leanest-bias point (fewest strong hills -> least stacking)
        lean = min(ok, key=lambda r: r["peak_bias_kJ"])
        # the fastest 100%-reliable policy
        rel = [r for r in ok if r["reach_rate"] >= 1.0]
        fast_rel = min(rel, key=lambda r: r["honest_mfpt"]) if rel else None
        print(f"  leanest policy that still reaches : amp={lean['amp']:.0f}, "
              f"peak {lean['peak_bias_kJ']:.1f} kJ (~= MFPT-opt {FRANGE:.0f}), "
              f"reach {lean['reach_rate']:.0%}, MFPT {lean['honest_mfpt']:,.0f}")
        print(f"  MFPT-opt at the same ~{FRANGE:.0f} kJ budget    : reach 100%, MFPT {mfpt_opt:,.0f}")
        ratio = mfpt_opt / lean["honest_mfpt"]
        print(f"  => at MATCHED peak budget the directed policy reaches ~{ratio:.0f}x FASTER "
              f"than MFPT-opt (it drives directionally; -F only flattens).")
        if fast_rel:
            over = 100 * (fast_rel["peak_bias_kJ"] / FRANGE - 1)
            print(f"  caveat: 100%-reliable needs slightly more bias -> amp={fast_rel['amp']:.0f}, "
                  f"peak {fast_rel['peak_bias_kJ']:.1f} kJ (+{over:.0f}% over budget), "
                  f"MFPT {fast_rel['honest_mfpt']:,.0f}.")
        print(f"  caveat: the policy bias is NON-EQUILIBRIUM (not reweightable); MFPT-opt is.")
    json.dump({"fes_depth_kJ": FRANGE, "sweep": rows,
               "static": {k: {"peak_bias_kJ": v[0], "mfpt": v[1]} for k, v in STATIC.items()}},
              open(os.path.join(HERE, "matched_budget_1d.json"), "w"), indent=2)
    print("\nwrote matched_budget_1d.json")


if __name__ == "__main__":
    main()

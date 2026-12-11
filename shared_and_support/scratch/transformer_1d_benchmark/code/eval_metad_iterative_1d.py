"""
ITERATIVE metadynamics reference in the SAME 1D env, with the bias-update cadence and
per-hill amplitude matched to the RL policy.

The RL policy deposits one Gaussian every MD_STEPS_PER_ACTION = 400 steps. A fair
reference must update at the same cadence -- the manuscript's metaD/MFPT code updates
every propagation_step = 5000 steps, 12.5x less often. This script deposits a metaD hill
(amplitude A, width sigma, at the CURRENT particle position -- standard "fill the well")
every `freq` steps and measures reaching time, reach rate, and bias budget.

Sweeping freq in {5000, 400} isolates the update-frequency effect; comparing to the RL at
the same amp + freq isolates the PLACEMENT strategy (metaD deposits AT the particle to fill
the well; the RL learned to deposit BEHIND it to push it toward the target).

Bias force is vectorised over the accumulated hills; hills that fall far behind the particle
are pruned (they no longer contribute), keeping it fast. Pure numpy.

Usage: python eval_metad_iterative_1d.py [n_seeds] [cap_steps]
"""
import sys, json, numpy as np
import surface_1d as S

DT_PS = 0.002; FRICTION = 1.0; KT = 8.31446261815324e-3 * 300.0; MASS = 12.0
trapz = getattr(np, "trapezoid", None) or np.trapz
GRID = np.linspace(0.6, 6.5, 1500)


def run_seed(amp, sigma, freq, seed, cap):
    rng = np.random.default_rng(80_000 + seed)
    x = float(S.START + 0.05 * rng.standard_normal()); v = 0.0
    hx = []                                  # hill centres (kept, pruned when far behind)
    hx_all = []                              # ALL hill centres (for the true bias budget)
    sig_v = np.sqrt(2.0 * FRICTION * KT * DT_PS / MASS)
    inv2s2 = 1.0 / (2.0 * sigma * sigma)
    for step in range(1, cap + 1):
        if (step - 1) % freq == 0:           # deposit at current position
            hx.append(x); hx_all.append(x)
            if len(hx) > 40:                 # prune hills >5 sigma behind (particle moves fwd)
                hx = [c for c in hx if c > x - 6.0 * sigma]
        Fb = 0.0
        if hx:
            a = np.asarray(hx); dx = x - a
            Fb = float(np.sum(amp * np.exp(-(dx * dx) * inv2s2) * dx * (2.0 * inv2s2)))
        F = S.background_F(x) + Fb
        v += (F / MASS) * DT_PS - FRICTION * v * DT_PS + sig_v * rng.standard_normal()
        x += v * DT_PS
        if abs(x - S.TARGET) < S.TARGET_RADIUS:
            return step, hx_all, sigma
    return None, hx_all, sigma


def bias_budget(hx_all, amp, sigma):
    if not hx_all:
        return 0.0, 0.0
    a = np.asarray(hx_all)
    V = np.sum(amp * np.exp(-((GRID[:, None] - a[None, :]) ** 2) / (2 * sigma * sigma)), axis=1)
    return float(V.max()), float(trapz(V, GRID))


def eval_cfg(amp, sigma, freq, n_seeds, cap):
    steps, peaks, ints, nh = [], [], [], []
    n_reach = 0
    for s in range(n_seeds):
        rs, hx_all, sg = run_seed(amp, sigma, freq, s, cap)
        pk, it = bias_budget(hx_all, amp, sg)
        peaks.append(pk); ints.append(it); nh.append(len(hx_all))
        if rs is not None:
            n_reach += 1; steps.append(rs)
    p = n_reach / n_seeds
    if p == 0:
        mfpt = None
    else:
        m = float(np.mean(steps))
        mfpt = m if p == 1.0 else m + (1 - p) / p * cap
    return {"amp": amp, "sigma": sigma, "freq": freq, "reach_rate": p,
            "honest_mfpt": mfpt,
            "median_reached": float(np.median(steps)) if steps else None,
            "peak_bias_kJ": float(np.median(peaks)), "integ_bias": float(np.median(ints)),
            "n_hills_median": float(np.median(nh))}


def main():
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    cap = int(sys.argv[2]) if len(sys.argv) > 2 else 240000
    sigma = 0.6
    print(f"iterative metaD (deposit at current pos), n_seeds={n_seeds}, cap={cap}, sigma={sigma}")
    print(f"{'amp':>4} {'freq':>6} {'reach':>6} {'peak_kJ':>8} {'n_hills':>8} {'honest_MFPT':>12} {'med_reached':>12}")
    rows = []
    for amp in [8, 20]:
        for freq in [5000, 400]:
            r = eval_cfg(amp, sigma, freq, n_seeds, cap)
            rows.append(r)
            mf = f"{r['honest_mfpt']:,.0f}" if r['honest_mfpt'] else "no-reach"
            md = f"{r['median_reached']:,.0f}" if r['median_reached'] else "-"
            print(f"{amp:>4} {freq:>6} {r['reach_rate']:>6.2f} {r['peak_bias_kJ']:>8.1f} "
                  f"{r['n_hills_median']:>8.0f} {mf:>12} {md:>12}")
    json.dump(rows, open("metad_iterative_1d.json", "w"), indent=2)
    print("\nwrote metad_iterative_1d.json")
    print("RL reference (same env): amp=8 -> MFPT 5,680; amp=20 -> MFPT 7,644 (freq=400, directed placement)")


if __name__ == "__main__":
    main()

"""
ITERATIVE MFPT-optimal reference in the SAME 1D env, matched to the RL in cadence and
per-hill amplitude -- the MFPT-opt analogue of eval_metad_iterative_1d.py.

Difference from metaD: metaD drops a hill AT the current particle position (fill-the-well,
undirected). Iterative MFPT-opt drops the SAME-amplitude hill at the position that most
reduces the EXACT absorbing MFPT from the current state to the target (optimal, directed).
The RL is the learned version of this. So this isolates: does a policy need to LEARN, or
does greedy exact-MFPT placement already give the directed, bias-efficient behaviour?

Every `freq` steps: for a coarse grid of candidate centres, build the exact rate matrix on
F0 + accumulated_bias + candidate_hill, solve the absorbing MFPT from the current position,
and keep the centre that minimises it. Sweep freq in {5000, 400} (manuscript vs RL cadence).

Pure numpy/scipy. Usage: python eval_mfptopt_iterative_1d.py [n_seeds] [cap_steps]
"""
import sys, json, numpy as np
import surface_1d as S
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

DT_PS = 0.002; FRICTION = 1.0; KT = 8.31446261815324e-3 * 300.0; MASS = 12.0
trapz = getattr(np, "trapezoid", None) or np.trapz

N = 220
XS = np.linspace(0.3, S.BOX_HIGH + 0.7, N)
DX = XS[1] - XS[0]
F0 = np.array([S.background_U(float(x)) for x in XS])
TARGET_MASK = np.abs(XS - S.TARGET) <= S.TARGET_RADIUS
CAND = XS[(XS > 0.8) & (XS < 6.2)][::3]        # ~coarse candidate hill centres
BUDGET_GRID = np.linspace(0.6, 6.5, 1500)


def absorbing_mfpt_from(Ftot, start_x):
    """MFPT from the grid state nearest start_x to the TARGET region."""
    pref = 1.0 / (DX * DX)
    dF = np.diff(Ftot)
    up = np.zeros(N); dn = np.zeros(N)
    up[:-1] = pref * np.exp(-dF / (2 * KT))
    dn[1:] = pref * np.exp(dF / (2 * KT))
    keep = ~TARGET_MASK
    idx = np.where(keep)[0]; pos = {g: k for k, g in enumerate(idx)}; m = len(idx)
    Q = lil_matrix((m, m))
    for k, i in enumerate(idx):
        diag = 0.0
        if i + 1 < N:
            diag += up[i]
            if keep[i + 1]: Q[k, pos[i + 1]] += up[i]
        if i - 1 >= 0:
            diag += dn[i]
            if keep[i - 1]: Q[k, pos[i - 1]] += dn[i]
        Q[k, k] -= diag
    t = spsolve((-Q).tocsr(), np.ones(m))
    si = int(np.argmin(np.abs(XS - start_x)))
    return float(t[pos.get(si, 0)])


def run_seed(amp, sigma, freq, seed, cap):
    rng = np.random.default_rng(90_000 + seed)
    x = float(S.START + 0.05 * rng.standard_normal()); v = 0.0
    hills = []                                   # (x0, amp, sigma)
    Vgrid = np.zeros(N)                          # accumulated bias on the rate-matrix grid
    sig_v = np.sqrt(2.0 * FRICTION * KT * DT_PS / MASS)
    inv2s2 = 1.0 / (2.0 * sigma * sigma)
    for step in range(1, cap + 1):
        if (step - 1) % freq == 0:
            # greedy: pick candidate centre minimising exact MFPT from current x
            best_c, best_m = None, np.inf
            for c in CAND:
                hill = amp * np.exp(-((XS - c) ** 2) * inv2s2)
                m = absorbing_mfpt_from(F0 + Vgrid + hill, x)
                if m < best_m:
                    best_m, best_c = m, c
            hills.append((float(best_c), amp, sigma))
            Vgrid = Vgrid + amp * np.exp(-((XS - best_c) ** 2) * inv2s2)
        # bias force from accumulated hills (vectorised)
        Fb = 0.0
        if hills:
            a = np.array([h[0] for h in hills]); dx = x - a
            Fb = float(np.sum(amp * np.exp(-(dx * dx) * inv2s2) * dx * (2.0 * inv2s2)))
        F = S.background_F(x) + Fb
        v += (F / MASS) * DT_PS - FRICTION * v * DT_PS + sig_v * rng.standard_normal()
        x += v * DT_PS
        if abs(x - S.TARGET) < S.TARGET_RADIUS:
            return step, hills
    return None, hills


def budget(hills, amp, sigma):
    if not hills:
        return 0.0, 0.0
    a = np.array([h[0] for h in hills])
    V = np.sum(amp * np.exp(-((BUDGET_GRID[:, None] - a[None, :]) ** 2) / (2 * sigma * sigma)), axis=1)
    return float(V.max()), float(trapz(V, BUDGET_GRID))


def eval_cfg(amp, sigma, freq, n_seeds, cap):
    steps, pk, it, nh, nr = [], [], [], [], 0
    for s in range(n_seeds):
        rs, hills = run_seed(amp, sigma, freq, s, cap)
        p, i = budget(hills, amp, sigma); pk.append(p); it.append(i); nh.append(len(hills))
        if rs is not None:
            nr += 1; steps.append(rs)
    p = nr / n_seeds
    mfpt = None if p == 0 else (np.mean(steps) if p == 1 else np.mean(steps) + (1 - p) / p * cap)
    return {"amp": amp, "freq": freq, "reach_rate": p,
            "honest_mfpt": (float(mfpt) if mfpt else None),
            "median_reached": (float(np.median(steps)) if steps else None),
            "peak_bias_kJ": float(np.median(pk)), "n_hills_median": float(np.median(nh))}


def main():
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    cap = int(sys.argv[2]) if len(sys.argv) > 2 else 120000
    sigma = 0.6
    print(f"iterative MFPT-opt (greedy exact-MFPT placement), n_seeds={n_seeds}, cap={cap}, N={N}")
    print(f"{'amp':>4} {'freq':>6} {'reach':>6} {'peak_kJ':>8} {'n_hills':>8} {'honest_MFPT':>12} {'med_reached':>12}")
    rows = []
    for amp in [8, 20]:
        for freq in [5000, 400]:
            r = eval_cfg(amp, sigma, freq, n_seeds, cap); rows.append(r)
            mf = f"{r['honest_mfpt']:,.0f}" if r['honest_mfpt'] else "no-reach"
            md = f"{r['median_reached']:,.0f}" if r['median_reached'] else "-"
            print(f"{amp:>4} {freq:>6} {r['reach_rate']:>6.2f} {r['peak_bias_kJ']:>8.1f} "
                  f"{r['n_hills_median']:>8.0f} {mf:>12} {md:>12}")
    json.dump(rows, open("mfptopt_iterative_1d.json", "w"), indent=2)
    print("\nwrote mfptopt_iterative_1d.json")
    print("reference: RL freq400 amp8 -> 5,680 (peak 79); amp20 -> 7,644 (peak 40)")
    print("           iter metaD freq400 amp8 -> 6,720 (peak 109); amp20 -> 10,407 (peak 147)")
    print("           converged static V=-F -> 32,087 (peak 38)")


if __name__ == "__main__":
    main()

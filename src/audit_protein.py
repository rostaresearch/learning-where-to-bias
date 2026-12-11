"""Pathway-distortion audit for the KRAS Pi-unbinding protein (Fig 6) —
adaptation of audit_lj.py to the protein system.

For each policy in `protein_trajs.npz` (produced by collect_protein_trajs.py),
build a 2-D MSM in (CV1 = Mg-P distance, orthogonal-feature = CV2 Arg789-Glu63
distance) space, DHAM-reweight to recover the unbiased generator K^0,
analytically tilt to K^b at the actually-applied bias V, and compute the two
retained diagnostics from the JCTC manuscript:

    Omega_J = sum_ij min(Jh^0_ij, Jh^b_ij)   in [0, 1], 1 = identical pathway
    D_edge  = (1/2) sum_ij Jh^0_ij |b_j - b_i|  >= 0, bias-induced edge-rate distortion

Basin convention (opposite of LJ, where CV=RMSD-to-B started HIGH): here CV1 is
the Mg-P distance, so the BOUND start is LOW CV (A) and the UNBOUND target is
HIGH CV (B).

Bootstrap 5-95% CIs by resampling the per-policy count matrix rows.

Usage:
  python audit_protein.py --trajs protein_trajs.npz --n-cv 10 --n-feat 6 --n-boot 200
"""
import argparse, json
import numpy as np
from scipy.linalg import solve

import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
# Try common locations for the helper module: alongside this script,
# in a sibling audit_framework/, or in ~/audit_framework/
_CANDIDATES = [
    HERE,
    os.path.normpath(os.path.join(HERE, "..", "audit_framework")),
    os.path.expanduser("~/audit_framework"),
]
for c in _CANDIDATES:
    if os.path.exists(os.path.join(c, "mechanism_audit_highd_n20.py")):
        sys.path.insert(0, c); break
from mechanism_audit_highd_n20 import (
    stationary_from_K, committor_K, positive_net_current, tilt_generator,
)

# Protein kT in kJ/mol at T=300K with R=8.314462618e-3 kJ/mol/K
KBT_KJMOL = 8.314462618e-3 * 300.0   # = 2.4943 kJ/mol


# ---------- 2-D MSM build from per-frame data ----------
def build_counts_2d(trajs, n_cv=10, n_feat=6, lag=1):
    """One MSM per policy. Returns dict: {policy: {C_all, V_state, ...}}."""
    out = {}
    # Pool CV and feat ranges over ALL trajectories so grids are comparable
    cv_all   = np.concatenate([t["cv"]   for t in trajs])
    feat_all = np.concatenate([t["feat"] for t in trajs])
    e_cv   = np.linspace(cv_all.min() - 1e-6,   cv_all.max() + 1e-6,   n_cv   + 1)
    e_feat = np.linspace(feat_all.min() - 1e-6, feat_all.max() + 1e-6, n_feat + 1)
    cv_centers   = 0.5 * (e_cv[:-1]   + e_cv[1:])
    feat_centers = 0.5 * (e_feat[:-1] + e_feat[1:])
    state_cv   = np.repeat(cv_centers, n_feat)
    state_feat = np.tile(feat_centers, n_cv)
    N = n_cv * n_feat

    by_policy = {}
    for traj in trajs:
        pol = traj["policy"]
        by_policy.setdefault(pol, []).append(traj)

    for pol, ts in by_policy.items():
        C = np.zeros((N, N))
        V_state = np.zeros(N)
        counts  = np.zeros(N)
        for t in ts:
            cv   = t["cv"];   feat = t["feat"];   V = t["V"]
            ic   = np.clip(np.digitize(cv,   e_cv)   - 1, 0, n_cv   - 1)
            ifv  = np.clip(np.digitize(feat, e_feat) - 1, 0, n_feat - 1)
            s    = ic * n_feat + ifv
            # respect trajectory boundaries (strict)
            for k in range(len(s) - lag):
                C[s[k], s[k + lag]] += 1.0
            for k in range(len(s)):
                V_state[s[k]] += V[k]
                counts[s[k]]  += 1
        C = 0.5 * (C + C.T)
        ok = counts > 0
        V_state[ok] = V_state[ok] / counts[ok]
        out[pol] = dict(C_all=C, V_state=V_state,
                         state_cv=state_cv, state_feat=state_feat,
                         e_cv=e_cv, e_feat=e_feat, N=N,
                         n_cv=n_cv, n_feat=n_feat)
    return out, dict(N=N, n_cv=n_cv, n_feat=n_feat,
                      state_cv=state_cv, state_feat=state_feat,
                      e_cv=e_cv, e_feat=e_feat)


# ---------- DHAM unbiasing (PLUS sign, with pre-symmetrise) ----------
def dham_unbias(C, V_state, KbT=KBT_KJMOL):
    V    = np.asarray(V_state, dtype=float).ravel()
    Csym = 0.5 * (C + C.T)
    dV   = V[None, :] - V[:, None]
    W    = np.exp(+0.5 * dV / KbT)
    Cu   = Csym * W
    row  = Cu.sum(axis=1, keepdims=True)
    M0   = np.zeros_like(Cu)
    ok   = row[:, 0] > 0
    M0[ok] = Cu[ok] / row[ok]
    return M0


# ---------- sparse-NN pseudocount for disconnected MSMs ----------
def _connected_via(C, A_set, B_set):
    A_in = [int(a) for a in A_set]
    B_in = set(int(b) for b in B_set)
    if not A_in or not B_in:
        return False
    G = (C > 0) | (C.T > 0)
    seen = {A_in[0]}; stk = [A_in[0]]
    while stk:
        u = stk.pop()
        for v in np.where(G[u])[0]:
            v = int(v)
            if v not in seen:
                seen.add(v); stk.append(v)
                if v in B_in:
                    return True
    return bool(seen & B_in)


def _nn_2d_pairs(N, n_cv, n_feat, visited):
    vis = set(int(v) for v in visited)
    pairs = []
    for i in vis:
        ic, ifv = divmod(i, n_feat)
        for dc, df in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            jc, jf = ic + dc, ifv + df
            if 0 <= jc < n_cv and 0 <= jf < n_feat:
                j = jc * n_feat + jf
                if j in vis:
                    pairs.append((i, j))
    return pairs


def regularise_if_disconnected(C, A_set, B_set, n_cv, n_feat, alpha=1e-3):
    if _connected_via(C, A_set, B_set):
        return C, False
    visited = np.where(C.sum(axis=1) + C.sum(axis=0) > 0)[0]
    pairs   = _nn_2d_pairs(C.shape[0], n_cv, n_feat, visited)
    Creg = C.copy()
    for (i, j) in pairs:
        Creg[i, j] += alpha; Creg[j, i] += alpha
    return Creg, True


# ---------- diagnostics ----------
def compute_omega_J_D_edge(C_all, V_state, A_set, B_set, n_cv, n_feat,
                            alpha_pseudo=1e-3):
    if not A_set or not B_set:
        return None
    C_used, _ = regularise_if_disconnected(C_all, A_set, B_set,
                                            n_cv=n_cv, n_feat=n_feat,
                                            alpha=alpha_pseudo)
    M0 = dham_unbias(C_used, V_state)
    K0 = M0 - np.eye(M0.shape[0])     # lag-1 generator
    b  = V_state / KBT_KJMOL
    Kb = tilt_generator(K0, b)
    pi0 = stationary_from_K(K0)
    pib = stationary_from_K(Kb)
    q0  = committor_K(K0, A_set, B_set, eps=1e-12)
    qb  = committor_K(Kb, A_set, B_set, eps=1e-12)
    Jh0 = positive_net_current(K0, pi0, q0)
    Jhb = positive_net_current(Kb, pib, qb)
    Omega_J = float(np.minimum(Jh0, Jhb).sum())
    D_edge  = 0.5 * float((Jh0 * np.abs(b[None, :] - b[:, None])).sum())
    return dict(Omega_J=Omega_J, D_edge=D_edge)


def bootstrap_audit(C_all, V_state, A_set, B_set, n_cv, n_feat,
                    n_boot=200, seed=0, alpha_pseudo=1e-3):
    rng = np.random.default_rng(seed)
    out = {"Omega_J": [], "D_edge": []}
    Ni = C_all.sum(axis=1)
    P  = np.zeros_like(C_all); ok = Ni > 0
    P[ok] = C_all[ok] / Ni[ok, None]
    N = C_all.shape[0]
    for _ in range(n_boot):
        C_b = np.zeros_like(C_all)
        for i in np.where(ok)[0]:
            row = rng.multinomial(int(Ni[i]), P[i])
            C_b[i] = row
        result = compute_omega_J_D_edge(C_b, V_state, A_set, B_set,
                                          n_cv=n_cv, n_feat=n_feat,
                                          alpha_pseudo=alpha_pseudo)
        if result is None:
            continue
        out["Omega_J"].append(result["Omega_J"])
        out["D_edge"].append(result["D_edge"])
    return {k: np.array(v) for k, v in out.items()}


# ---------- A/B definitions on the bias-CV ----------
def define_AB(state_cv, e_cv, A_cv_max, B_cv_min):
    """States with mean_cv <= A_cv_max → A; mean_cv >= B_cv_min → B."""
    A = [int(i) for i, c in enumerate(state_cv) if c <= A_cv_max]
    B = [int(i) for i, c in enumerate(state_cv) if c >= B_cv_min]
    return A, B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trajs",   default="protein_trajs.npz")
    ap.add_argument("--out",     default="protein_audit.json")
    ap.add_argument("--n-cv",    type=int, default=10)
    ap.add_argument("--n-feat",  type=int, default=6)
    ap.add_argument("--n-boot",  type=int, default=200)
    ap.add_argument("--a-cv-max", type=float, default=None,
                    help="A set (bound): states with mean_cv <= this. Default: 30th percentile.")
    ap.add_argument("--b-cv-min", type=float, default=None,
                    help="B set (unbound): states with mean_cv >= this. Default: 70th percentile.")
    args = ap.parse_args()

    npz = np.load(args.trajs, allow_pickle=True)
    trajs = list(npz["trajs"])
    print(f"Loaded {len(trajs)} trajs from {args.trajs}")
    pols = sorted(set(t["policy"] for t in trajs))
    print(f"Policies: {pols}")

    msm, grid = build_counts_2d(trajs, n_cv=args.n_cv, n_feat=args.n_feat)
    state_cv = grid["state_cv"]
    e_cv     = grid["e_cv"]

    # A/B: protein CV1 = Mg-P distance, so the BOUND start is LOW CV (A) and the
    # UNBOUND target is HIGH CV (B) — opposite orientation to the LJ audit.
    cv_all = np.concatenate([t["cv"] for t in trajs])
    A_cv_max = args.a_cv_max if args.a_cv_max is not None else float(np.quantile(cv_all, 0.30))
    B_cv_min = args.b_cv_min if args.b_cv_min is not None else float(np.quantile(cv_all, 0.70))
    # We want A = LOW cv (bound start), B = HIGH cv (unbound target).
    A_set = [int(i) for i, c in enumerate(state_cv) if c <= A_cv_max]
    B_set = [int(i) for i, c in enumerate(state_cv) if c >= B_cv_min]
    print(f"A (bound, low CV <= {A_cv_max:.3f}): {len(A_set)} states; "
          f"B (unbound, high CV >= {B_cv_min:.3f}): {len(B_set)} states")

    results = {}
    for pol in pols:
        data = msm[pol]
        n_frames = int(data["C_all"].sum() + 0.5)
        n_visited = int((data["C_all"].sum(axis=1) + data["C_all"].sum(axis=0) > 0).sum())
        connected = _connected_via(data["C_all"], A_set, B_set)
        print(f"\n--- {pol} ---  n_count_pairs={n_frames}  visited_states={n_visited}  "
              f"connected(A→B)={connected}")
        # Canonical (no bootstrap)
        canon = compute_omega_J_D_edge(data["C_all"], data["V_state"],
                                         A_set, B_set,
                                         n_cv=args.n_cv, n_feat=args.n_feat)
        # Bootstrap
        boot = bootstrap_audit(data["C_all"], data["V_state"], A_set, B_set,
                                n_cv=args.n_cv, n_feat=args.n_feat,
                                n_boot=args.n_boot, seed=42)
        OJ = boot["Omega_J"]; DE = boot["D_edge"]
        med = lambda x: float(np.median(x)) if len(x) else float("nan")
        ci  = lambda x: (float(np.quantile(x, 0.05)), float(np.quantile(x, 0.95))) if len(x) else (float("nan"), float("nan"))
        results[pol] = {
            "canonical":  canon,
            "Omega_J":    {"median": med(OJ), "ci90": ci(OJ), "n_boot": int(len(OJ))},
            "D_edge":     {"median": med(DE), "ci90": ci(DE), "n_boot": int(len(DE))},
            "n_frames":   n_frames,
            "n_visited":  n_visited,
            "connected":  bool(connected),
            "V_state_mean":  float(np.mean(data["V_state"])),
            "V_state_max":   float(np.max(data["V_state"])),
        }
        print(f"  Omega_J = {med(OJ):.3f}  90%CI [{ci(OJ)[0]:.3f}, {ci(OJ)[1]:.3f}]")
        print(f"  D_edge  = {med(DE):.3f}  90%CI [{ci(DE)[0]:.3f}, {ci(DE)[1]:.3f}]")
        print(f"  V_state mean/max = {results[pol]['V_state_mean']:.3f} / {results[pol]['V_state_max']:.3f} kJ/mol")

    with open(args.out, "w") as f:
        json.dump({
            "grid":   dict(n_cv=int(args.n_cv), n_feat=int(args.n_feat)),
            "A_cv_max": float(A_cv_max),
            "B_cv_min": float(B_cv_min),
            "results": results,
        }, f, indent=2)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()

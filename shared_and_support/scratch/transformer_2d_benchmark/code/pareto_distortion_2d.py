"""
2D reactive-flux DISTORTION analysis + accuracy-distortion PARETO
for MFPT-optimized bias.   (for Baowen / Tingyue)

Question this answers
---------------------
An MFPT-minimizing bias can accelerate A->B a lot (you saw ~3505 -> ~372,
~9.4x). But is the *mechanism* preserved, or does the bias reroute the
transition through a different channel? This script quantifies the
accuracy-vs-pathway-distortion trade-off on the 2D model and draws it as a
Pareto front, with FES + reactive-current streamline pictures so you can see
any rerouting.

What it computes (transition-path theory, TPT)
----------------------------------------------
For the unbiased model and for each biased model:
  committor q+  (q=0 on A, q=1 on B),
  net reactive current  F_ab = f_ab - f_ba,  f_ab = pi_a (1-q_a) L_ab q_b,
then the distortion of the biased route relative to the unbiased reference:
  Omega_J  = sum_ab min( Fhat_ref , Fhat_bias )   in [0,1]
             (Fhat = L1-normalized positive net current; 1 = identical route),
  D_edge   = sum_ab Fhat_ref * | log( rate_bias / rate_ref ) |  (edge-rate distortion),
  rho_q    = Spearman correlation of the two committors.
Acceleration is MFPT_unbiased / MFPT_bias. The Pareto plots speedup vs the
distortion 1-Omega_J; the "knee" is the bias that accelerates without rerouting.

Conventions (match DHAM2D)
--------------------------
K is the column-convention rate matrix used by DHAM2D (K[i,i] = -sum(K[:,i])),
so the row-generator is L = K^T (L[a,b] = rate a->b). Biasing follows
MSM._bias_K exactly: K_biased[i,j] = K[i,j]*exp((V_j - V_i)/(2 kBT)).
States are the C-order ravel of the (N,N) grid; A = start_index, B = end_index.

USAGE
-----
  python pareto_distortion_2d.py --selftest          # verify the machinery
  python pareto_distortion_2d.py --npz your_run.npz  # run on your data

Your .npz needs (see save_example_npz for a template):
  K            (N^2, N^2) unbiased rate matrix (DHAM2D column convention)
  X, Y         (N, N)     meshgrids  (qspace)
  start_index, end_index  ints       A and B states
  kBT          float
  best_params  (5*num_gaussian,)     best Gaussian bias from the optimizer
  candidate_params (n_cand, 5*num_gaussian)  OPTIONAL: all tried candidates
                                             (reuse the optimizer's 1000 tries)
Only numpy/scipy/matplotlib are required (no OpenMM, no DHAM2D import).
"""
import argparse
import numpy as np
from scipy.linalg import expm
from scipy.stats import spearmanr

KBT_DEFAULT = 0.5981


# --------------------------------------------------------------------------
# bias reconstruction (identical to util.gaussian_2D / MSM._bias_K)
# --------------------------------------------------------------------------
def gaussian_2D(params, x, y):
    A, x0, y0, sx, sy = params
    return A * np.exp(-((x - x0) ** 2 / (2 * sx ** 2) + (y - y0) ** 2 / (2 * sy ** 2)))


def total_bias_2d(X, Y, gaussian_params):
    """Sum of Gaussians on the grid, exactly as util.get_total_bias_2d."""
    g = np.asarray(gaussian_params, float)
    n = len(g) // 5
    a, bx, by, cx, cy = (g[0:n], g[n:2 * n], g[2 * n:3 * n],
                         g[3 * n:4 * n], g[4 * n:5 * n])
    V = np.zeros_like(X, dtype=float)
    for i in range(n):
        V += gaussian_2D([a[i], bx[i], by[i], cx[i], cy[i]], X, Y)
    return V


def bias_K(K, V_grid, kBT):
    """Rebuild the biased rate matrix exactly as MSM._bias_K, vectorized.
    V_grid is the bias on the (N,N) grid; it is C-order raveled to match K.
    Off-diagonals of K are non-zero only for grid neighbours, so the
    element-wise reweight automatically respects adjacency."""
    V = np.asarray(V_grid, float).ravel(order='C')
    dV = V[None, :] - V[:, None]                       # dV[i,j] = V_j - V_i
    Kb = K * np.exp(dV / (2.0 * kBT))
    np.fill_diagonal(Kb, 0.0)
    Kb[np.diag_indices_from(Kb)] = -Kb.sum(axis=0)     # column sums -> 0
    return Kb


# --------------------------------------------------------------------------
# stationary distribution, MFPT, committor, reactive current
# --------------------------------------------------------------------------
def stationary_from_K(K):
    """pi with K pi = 0 (column generator)."""
    w, v = np.linalg.eig(K)
    pe = np.real(v[:, int(np.argmin(np.abs(w)))])
    pe = np.abs(pe)
    return pe / pe.sum()


def mfpt_matrix(K, peq):
    """MFPT(i->j) via the equilibrium-shifted fundamental matrix, in the
    CORRECT (DHAM1D) form  A = 1 peq^T - K^T  (rows of the projector are peq).
    Returns MFPT in rate-matrix time units (multiply by your lag/time_step to
    get physical time). MFPT(i->j) = (Z_jj - Z_ij)/peq_j with Z = A^{-1}."""
    n = K.shape[0]
    proj = np.outer(np.ones(n), peq)                   # [i,j] = peq_j  = |1><pi|
    Z = np.linalg.inv(proj - K.T)
    M = np.zeros((n, n))
    for j in range(n):
        if peq[j] > 0:
            M[:, j] = (Z[j, j] - Z[:, j]) / peq[j]
    return M


def absorbing_mfpt(L, B):
    """MFPT to set B from every state, from the row-generator L (= K^T):
    solve  L_II t_I = -1,  t_B = 0.  Independent cross-check of mfpt_matrix."""
    n = L.shape[0]
    I = np.setdiff1d(np.arange(n), np.atleast_1d(B))
    t = np.zeros(n)
    t[I] = np.linalg.solve(L[np.ix_(I, I)], -np.ones(len(I)))
    return t


def committor(L, A, B):
    """Forward committor for row-generator L: L q = 0 on the interior,
    q=0 on A, q=1 on B."""
    n = L.shape[0]
    A = np.atleast_1d(A); B = np.atleast_1d(B)
    I = np.setdiff1d(np.arange(n), np.concatenate([A, B]))
    q = np.zeros(n); q[B] = 1.0
    if len(I):
        q[I] = np.linalg.solve(L[np.ix_(I, I)], -L[np.ix_(I, B)].sum(1))
    return np.clip(q, 0.0, 1.0)


def reactive_current(L, pi, q):
    """Net reactive current F_ab = f_ab - f_ba, f_ab = pi_a (1-q_a) L_ab q_b."""
    qm = 1.0 - q
    f = (pi * qm)[:, None] * L * q[None, :]
    np.fill_diagonal(f, 0.0)
    return f - f.T


# --------------------------------------------------------------------------
# distortion metrics (biased route vs unbiased reference)
# --------------------------------------------------------------------------
def _norm_pos(F):
    P = np.maximum(F, 0.0)
    s = P.sum()
    return P / s if s > 0 else P


def omega_J(F_ref, F_bias):
    """Reactive-current overlap in [0,1]; 1 = identical normalized route."""
    return float(np.minimum(_norm_pos(F_ref), _norm_pos(F_bias)).sum())


def d_edge(F_ref, L_ref, L_bias):
    """Current-weighted edge-rate distortion on current-carrying edges."""
    w = _norm_pos(F_ref)
    m = (w > 0) & (L_ref > 0) & (L_bias > 0)
    if not m.any():
        return 0.0
    return float((w[m] * np.abs(np.log(L_bias[m] / L_ref[m]))).sum())


def flux_across_cuts(F, q, nlev=15):
    """F(q*) across isocommittor cuts; for a self-consistent committor this is
    q*-independent (a validity check), not a distortion metric."""
    idx = np.arange(len(q))
    lev = np.linspace(q.min() + 1e-3, q.max() - 1e-3, nlev)
    out = []
    for c in lev:
        S = idx[q < c]; nS = idx[q >= c]
        out.append(F[np.ix_(S, nS)].sum())
    return np.array(out)


def analyze_model(K, pi, A, B):
    """Everything for one model: committor, current, rates, MFPT(A->B)."""
    L = K.T                                            # row-generator
    q = committor(L, A, B)
    F = reactive_current(L, pi, q)
    t = absorbing_mfpt(L, B)
    return dict(L=L, q=q, F=F, mfpt=float(t[int(np.atleast_1d(A)[0])]))


# --------------------------------------------------------------------------
# grid streamline field for plotting
# --------------------------------------------------------------------------
def current_field(F, X, Y):
    """Coarse net-current vector at each grid cell: sum over neighbours of the
    net current times the unit displacement toward that neighbour."""
    N = X.shape[0]
    xy = np.column_stack([X.ravel(order='C'), Y.ravel(order='C')])
    U = np.zeros(len(xy)); Vv = np.zeros(len(xy))
    Fp = np.maximum(F, 0.0)
    A_idx, B_idx = np.nonzero(Fp)
    for a, b in zip(A_idx, B_idx):
        d = xy[b] - xy[a]; nrm = np.hypot(*d)
        if nrm > 0:
            U[a] += Fp[a, b] * d[0] / nrm
            Vv[a] += Fp[a, b] * d[1] / nrm
    return (U.reshape(N, N, order='C'), Vv.reshape(N, N, order='C'))


# --------------------------------------------------------------------------
# driver: reference + candidates -> Pareto table + figures
# --------------------------------------------------------------------------
def run(K, X, Y, start_index, end_index, kBT, best_params,
        candidate_params=None, outprefix="pareto2d"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    A, B = int(start_index), int(end_index)
    peq0 = stationary_from_K(K)
    ref = analyze_model(K, peq0, A, B)
    print(f"[reference] MFPT(A->B) = {ref['mfpt']:.4g}   "
          f"(absorbing solve; multiply by your lag/time_step for physical time)")
    # sanity vs the DHAM1D-form fundamental matrix
    Mm = mfpt_matrix(K, peq0)
    print(f"[reference] fundamental-matrix MFPT = {Mm[A, B]:.4g}  "
          f"(should match the absorbing solve above)")

    cands = [("best", np.asarray(best_params, float))]
    if candidate_params is not None:
        cp = np.atleast_2d(candidate_params)
        cands += [(f"cand{i}", cp[i]) for i in range(len(cp))]

    rows = []
    Fbest = None
    for label, params in cands:
        Kb = bias_K(K, total_bias_2d(X, Y, params), kBT)
        peqb = stationary_from_K(Kb)
        m = analyze_model(Kb, peqb, A, B)
        oJ = omega_J(ref['F'], m['F'])
        de = d_edge(ref['F'], ref['L'], m['L'])
        rho = spearmanr(ref['q'], m['q']).statistic
        speed = ref['mfpt'] / m['mfpt'] if m['mfpt'] > 0 else np.inf
        rows.append((label, m['mfpt'], speed, oJ, de, rho))
        if label == "best":
            Fbest = m['F']; peq_best = peqb
    rows.sort(key=lambda r: r[1])   # by MFPT

    # write table
    with open(f"{outprefix}_distortion.csv", "w") as fh:
        fh.write("label,mfpt,speedup,omega_J,d_edge,rho_committor\n")
        for r in rows:
            fh.write(f"{r[0]},{r[1]:.6g},{r[2]:.4g},{r[3]:.4f},{r[4]:.4f},{r[5]:.4f}\n")
    print(f"\nwrote {outprefix}_distortion.csv")
    print(f"{'label':<8}{'MFPT':>10}{'speedup':>9}{'Omega_J':>9}"
          f"{'D_edge':>8}{'rho_q':>7}")
    for r in rows[:12]:
        print(f"{r[0]:<8}{r[1]:>10.4g}{r[2]:>9.2f}{r[3]:>9.3f}{r[4]:>8.3f}{r[5]:>7.3f}")

    # Pareto figure
    spd = np.array([r[2] for r in rows]); dis = 1.0 - np.array([r[3] for r in rows])
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(spd, dis, s=28, c='steelblue', edgecolor='k', linewidths=0.4, alpha=0.8)
    ib = [r[0] for r in rows].index("best")
    ax.scatter(spd[ib], dis[ib], s=140, marker='*', c='crimson',
               edgecolor='k', zorder=5, label='best MFPT')
    ax.set_xlabel('acceleration  (MFPT$_{unb}$/MFPT$_{bias}$)', fontsize=13)
    ax.set_ylabel('pathway distortion  $1-\\Omega_J$', fontsize=13)
    ax.set_title('Accuracy--distortion Pareto (2D)', fontsize=13)
    ax.legend(fontsize=11); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(f"{outprefix}_pareto.png", dpi=180); plt.close(fig)
    print(f"wrote {outprefix}_pareto.png")

    # FES + reactive-current streamlines: reference vs best
    F0 = -kBT * np.log(np.maximum(peq0, 1e-300)); F0 = (F0 - F0.min()).reshape(
        X.shape, order='C')
    Fb = -kBT * np.log(np.maximum(peq_best, 1e-300)); Fb = (Fb - Fb.min()).reshape(
        X.shape, order='C')
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (Fes, Fcur, ttl) in zip(
            axs, [(F0, ref['F'], 'unbiased'), (Fb, Fbest, 'biased (best)')]):
        ax.contourf(X, Y, Fes, 30, cmap='viridis')
        U, Vv = current_field(Fcur, X, Y)
        sp = np.hypot(U, Vv)
        if sp.max() > 0:
            ax.streamplot(X, Y, U, Vv, color='w', density=1.1, linewidth=0.8,
                          arrowsize=0.9)
        xy = np.column_stack([X.ravel(order='C'), Y.ravel(order='C')])
        ax.plot(*xy[A], 'o', c='cyan', ms=9, mec='k'); ax.text(*xy[A], ' A', color='cyan')
        ax.plot(*xy[B], 's', c='magenta', ms=9, mec='k'); ax.text(*xy[B], ' B', color='magenta')
        ax.set_title(f'{ttl}: reactive-current streamlines', fontsize=12)
    fig.tight_layout(); fig.savefig(f"{outprefix}_streamlines.png", dpi=180); plt.close(fig)
    print(f"wrote {outprefix}_streamlines.png")
    return rows


# --------------------------------------------------------------------------
# .npz template
# --------------------------------------------------------------------------
def save_example_npz(path, K, X, Y, start_index, end_index, kBT, best_params,
                     candidate_params=None):
    d = dict(K=K, X=X, Y=Y, start_index=start_index, end_index=end_index,
             kBT=kBT, best_params=best_params)
    if candidate_params is not None:
        d['candidate_params'] = candidate_params
    np.savez_compressed(path, **d)


# --------------------------------------------------------------------------
# self-test: synthetic two-channel 2D surface, verify the machinery
# --------------------------------------------------------------------------
def _build_K_from_fes(F, kBT):
    """DHAM2D-style nearest-neighbour rate matrix from a 2D FES grid F (N,N).
    K[i,j] = exp((F_j - F_i)/2kBT) for 4-neighbours; K[i,i] = -sum(K[:,i])."""
    N = F.shape[0]; n = N * N
    Fr = F.ravel(order='C')
    K = np.zeros((n, n))
    for ix in range(N):
        for iy in range(N):
            i = ix * N + iy
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                jx, jy = ix + dx, iy + dy
                if 0 <= jx < N and 0 <= jy < N:
                    j = jx * N + jy
                    K[i, j] = np.exp((Fr[j] - Fr[i]) / (2 * kBT))
    for i in range(n):
        K[i, i] = -K[:, i].sum()
    return K


def selftest():
    print("=" * 68)
    print("SELF-TEST: two-channel 2D surface")
    print("=" * 68)
    kBT = KBT_DEFAULT
    N = 24
    xs = np.linspace(0, 2 * np.pi, N)
    X, Y = np.meshgrid(xs, xs)               # X[iy,ix]=xs[ix]; C-ravel index=ix*N+iy
    # proper DOUBLE WELL in x (minima at pi +/- d) + y-confinement to the bottom,
    # plus a central barrier ridge graded in y (lower at the bottom) so the
    # unbiased reactive current prefers the bottom channel.
    d, yA = 1.8, 1.6
    Fx = 2.5 * ((X - np.pi) ** 2 / d ** 2 - 1.0) ** 2       # wells at x=pi +/- d
    Fy = 0.35 * (Y - yA) ** 2                                # confine to y=yA
    ridge = 3.0 * np.exp(-((X - np.pi) ** 2) / (2 * 0.45 ** 2)) * (0.25 + 0.75 * Y / (2 * np.pi))
    F = Fx + Fy + ridge
    K = _build_K_from_fes(F, kBT)
    peq = stationary_from_K(K)
    def idx(xv, yv):
        # state index consistent with the (row=y, col=x) grid and the C-order
        # ravel used everywhere below: coord(state s) = (xs[s%N], xs[s//N]).
        col = np.argmin(np.abs(xs - xv)); row = np.argmin(np.abs(xs - yv))
        return row * N + col
    A = idx(np.pi - d, yA); B = idx(np.pi + d, yA)

    ref = analyze_model(K, peq, A, B)
    ok = True

    # (1) committor at A ~ 0, at B ~ 1, monotone-ish
    c1 = abs(ref['q'][A]) < 1e-6 and abs(ref['q'][B] - 1) < 1e-6
    print(f"(1) committor q(A)={ref['q'][A]:.2e} q(B)={ref['q'][B]:.3f}  -> {'OK' if c1 else 'FAIL'}")
    ok &= c1

    # (2) MFPT: absorbing solve == fundamental-matrix (correct form)
    Mm = mfpt_matrix(K, peq)
    rel = abs(Mm[A, B] - ref['mfpt']) / ref['mfpt']
    c2 = rel < 1e-6
    print(f"(2) MFPT absorbing={ref['mfpt']:.4g}  fundamental={Mm[A,B]:.4g}  "
          f"rel.diff={rel:.1e} -> {'OK' if c2 else 'FAIL'}")
    ok &= c2

    # (2b) DHAM2D-style formula (matmul bug check): A = (peq.T @ ones) - K.T
    onevec = np.ones((N * N, 1))
    A_dham2d = (peq.T @ onevec) - K.T          # reproduces DHAM2D/MSM.py line 197
    Z2 = np.linalg.inv(A_dham2d)
    m_dham2d = (Z2[B, B] - Z2[A, B]) / peq[B]
    c2b = abs(m_dham2d - ref['mfpt']) / ref['mfpt'] < 1e-6
    print(f"(2b) DHAM2D-style (peq.T @ onevec) MFPT={m_dham2d:.4g}  "
          f"vs correct {ref['mfpt']:.4g} -> "
          f"{'matches (rank-1 shift cancels in MFPT differences: DHAM2D MFPT is fine)' if c2b else 'DIFFERS -- report to Edina'}")
    ok &= c2b

    # (3) flux across isocommittor cuts is q*-independent (self-consistency)
    Fq = flux_across_cuts(ref['F'], ref['q'])
    cv = Fq.std() / abs(Fq.mean())
    c3 = cv < 1e-6
    print(f"(3) isocommittor flux CV = {cv:.1e} (identity, ~0) -> {'OK' if c3 else 'FAIL'}")
    ok &= c3

    # (4) Omega_J(ref,ref) == 1
    c4 = abs(omega_J(ref['F'], ref['F']) - 1.0) < 1e-9
    print(f"(4) Omega_J(ref,ref) = {omega_J(ref['F'], ref['F']):.6f} -> {'OK' if c4 else 'FAIL'}")
    ok &= c4

    def bias_params(x0, y0, amp, s=0.7):
        return np.array([amp, x0, y0, s, s])   # one Gaussian: -amp lowers the barrier

    # (5) distortion responds monotonically to bias strength: a bias that
    #     increasingly reshapes the barrier increasingly changes the route,
    #     so Omega_J decreases monotonically from 1 as |amp| grows.
    amps = [0.0, -0.5, -1.5, -4.0]
    oJs = []
    for amp in amps:
        Kb = bias_K(K, total_bias_2d(X, Y, bias_params(np.pi, yA, amp)), kBT)
        mb = analyze_model(Kb, stationary_from_K(Kb), A, B)
        oJs.append(omega_J(ref['F'], mb['F']))
    mono = all(oJs[i] >= oJs[i + 1] - 1e-9 for i in range(len(oJs) - 1))
    c5 = abs(oJs[0] - 1.0) < 1e-9 and oJs[-1] < oJs[0] and mono
    print(f"(5) Omega_J vs bias amp {amps}:")
    print(f"      {[round(v,3) for v in oJs]}  (1.0 at 0, monotone down) -> {'OK' if c5 else 'FAIL'}")
    ok &= c5

    # (6) locality: a bias ON the barrier distorts the route more than an equal
    #     bias placed OFF the reactive path (in an unused corner).
    on_path = bias_K(K, total_bias_2d(X, Y, bias_params(np.pi, yA, -2.0)), kBT)
    off_path = bias_K(K, total_bias_2d(X, Y, bias_params(np.pi, 2 * np.pi - 0.6, -2.0)), kBT)
    oJ_on = omega_J(ref['F'], analyze_model(on_path, stationary_from_K(on_path), A, B)['F'])
    oJ_off = omega_J(ref['F'], analyze_model(off_path, stationary_from_K(off_path), A, B)['F'])
    c6 = oJ_on < oJ_off
    print(f"(6) on-path bias Omega_J={oJ_on:.3f} < off-path Omega_J={oJ_off:.3f} "
          f"-> {'OK' if c6 else 'FAIL'}")
    ok &= c6

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    # exercise the full driver + figures on this synthetic case
    run(K, X, Y, A, B, kBT, bias_params(np.pi, yA, -2.0),
        candidate_params=np.vstack([bias_params(np.pi, yA, a) for a in
                                    (-0.5, -1.5, -2.5, -4.0)]),
        outprefix="selftest_pareto2d")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--npz", type=str, help="your run (see save_example_npz keys)")
    ap.add_argument("--out", type=str, default="pareto2d")
    a = ap.parse_args()
    if a.selftest:
        import sys
        sys.exit(0 if selftest() else 1)
    if a.npz:
        d = np.load(a.npz, allow_pickle=True)
        run(d["K"], d["X"], d["Y"], int(d["start_index"]), int(d["end_index"]),
            float(d["kBT"]) if "kBT" in d else KBT_DEFAULT, d["best_params"],
            candidate_params=d["candidate_params"] if "candidate_params" in d else None,
            outprefix=a.out)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()

"""
Protein-side analysis suite: CV1 / transition paths, PCA, Fisher-CV chemistry,
and an honest performance panel for the KRAS-GDP-Pi-Mg phosphate-release system.

Data actually available in this repo (all analyses below are limited by it):
  protein_trajs.npz          2 hand + 2 unbiased, 400 frames, CV1 only 3.11-3.47 A
  protein_trajs_clipped.npz  2 hand + 2 unbiased, 800 frames, hand reaches 6.3-7.5 A
  src/protein_fisher_ensemble.npz  41 frames x 264 pocket atoms x 3, Mg-P 3.31-8.48 A
                                    -> the ONLY atomistic ensemble spanning the transition
  src/md_protein_fisher_{pairs,starts,targets}.npy  top-15 Fisher pair distances

Outputs -> figures/
  fig7_cv1_paths.png       CV1 transition paths, bias work, CV1 FES
  fig8_pca.png             PCA of the pocket ensemble along the release coordinate
  fig9_fisher_chemistry.png  Fisher CV selection + per-residue mechanism
  fig10_protein_performance.png  what can and cannot be claimed at current n

Usage:
  PYTHONPATH=src python src/analyze_protein.py
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from scipy.stats import pearsonr, spearmanr, gaussian_kde

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
FIGDIR = os.path.join(ROOT, "figures")
os.makedirs(FIGDIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
})

KBT = 8.314462618e-3 * 300.0        # 2.4943 kJ/mol
START_A, TARGET_A = 3.32, 12.00     # env_protein.py
BOUND_MAX, UNBOUND_MIN = 4.0, 8.5   # physical thresholds (Zhengyu unbound = 8.5 A)
DT_PS_PER_FRAME = 40 * 0.002        # DCDFREQ * STEPSIZE = 0.08 ps

COL = {"hand": "#c0392b", "unbiased": "#2471a3", "bc": "#1e8449"}


def load_trajs(fn):
    d = np.load(os.path.join(ROOT, fn), allow_pickle=True)
    return list(d["trajs"])


# ============================================================
# FIG 7 — CV1 and transition paths
# ============================================================
def fig7():
    t_raw = load_trajs("protein_trajs.npz")
    t_clip = load_trajs("protein_trajs_clipped.npz")

    fig = plt.figure(figsize=(12.5, 7.4))
    gs = fig.add_gridspec(2, 3, hspace=0.36, wspace=0.28)

    def thresholds(ax, xmax):
        ax.axhspan(0, BOUND_MAX, color="#3498db", alpha=0.10, lw=0)
        ax.axhspan(UNBOUND_MIN, 14, color="#27ae60", alpha=0.10, lw=0)
        ax.axhline(START_A, color="#7f8c8d", ls=":", lw=1)
        ax.axhline(UNBOUND_MIN, color="#27ae60", ls="--", lw=1.3)
        ax.axhline(TARGET_A, color="#c0392b", ls="--", lw=1.5)
        ax.annotate("TARGET 12.0 $\\AA$", (xmax * 0.99, TARGET_A + 0.2), ha="right",
                    color="#c0392b", fontsize=7.5, fontweight="bold")
        ax.annotate("unbound threshold 8.5 $\\AA$", (xmax * 0.99, UNBOUND_MIN + 0.2),
                    ha="right", color="#27ae60", fontsize=7.5)
        ax.annotate("bound basin", (xmax * 0.02, 1.0), fontsize=7.5, color="#2471a3")

    def plot_paths(ax, ts, title):
        seen = set()
        for t in ts:
            cv = np.asarray(t["cv"]); ti = np.arange(len(cv)) * DT_PS_PER_FRAME
            pol = t["policy"]
            ax.plot(ti, cv, lw=1.1, color=COL[pol], alpha=0.85,
                    label=None if pol in seen else f"{pol} (n=2)")
            seen.add(pol)
        thresholds(ax, len(np.asarray(ts[0]["cv"])) * DT_PS_PER_FRAME)
        ax.set_ylim(0, 13.5)
        ax.set_xlabel("time (ps)")
        ax.set_title(title)
        ax.legend(fontsize=7.5, loc="center right")

    # (a) raw dataset — the one behind protein_audit.json
    ax = fig.add_subplot(gs[0, 0])
    plot_paths(ax, t_raw, "(a) protein_trajs.npz — the audit input\n"
                          "Pi NEVER unbinds (max 3.47 $\\AA$)")
    ax.set_ylabel("CV1 = $|r_P - r_{Mg}|$ ($\\AA$)")

    # (b) clipped dataset — the ones that move
    ax = fig.add_subplot(gs[0, 1])
    plot_paths(ax, t_clip, "(b) protein_trajs_clipped.npz\n"
                           "hand reaches 6.3-7.5 $\\AA$ — still short of 8.5")
    ax.set_ylabel("CV1 ($\\AA$)")

    # (c) accumulated bias work
    ax = fig.add_subplot(gs[0, 2])
    for t in t_clip:
        V = np.asarray(t["V"]); ti = np.arange(len(V)) * DT_PS_PER_FRAME
        ax.plot(ti, V / KBT, lw=1.1, color=COL[t["policy"]], alpha=0.85)
    ax.set_xlabel("time (ps)"); ax.set_ylabel("applied bias $V$ ($k_BT$)")
    ax.set_title("(c) Bias energy deposited\n(clipped set; unbiased $\\equiv$ 0)")
    ax.grid(alpha=0.25)

    # (d) CV1 distributions
    ax = fig.add_subplot(gs[1, 0])
    for name, ts in [("raw", t_raw), ("clipped", t_clip)]:
        for pol in ("hand", "unbiased"):
            cv = np.concatenate([np.asarray(t["cv"]) for t in ts if t["policy"] == pol])
            ls = "-" if name == "clipped" else ":"
            xs = np.linspace(3.0, 8.0, 300)
            ax.plot(xs, gaussian_kde(cv)(xs), ls=ls, lw=1.6, color=COL[pol],
                    label=f"{pol} ({name})")
    ax.axvline(UNBOUND_MIN, color="#27ae60", ls="--", lw=1.2)
    ax.set_xlabel("CV1 ($\\AA$)"); ax.set_ylabel("density")
    ax.set_title("(d) CV1 sampling density\nno density anywhere near unbound")
    ax.legend(fontsize=7)

    # (e) work-vs-displacement
    ax = fig.add_subplot(gs[1, 1])
    for name, ts, mk in [("raw", t_raw, "o"), ("clipped", t_clip, "s")]:
        for t in ts:
            if t["policy"] != "hand":
                continue
            cv = np.asarray(t["cv"]); V = np.asarray(t["V"])
            ax.scatter(V / KBT, cv, s=4, alpha=0.25, marker=mk,
                       color="#c0392b" if name == "clipped" else "#e67e22")
    ax.axhline(UNBOUND_MIN, color="#27ae60", ls="--", lw=1.2)
    ax.set_xlabel("applied bias $V$ ($k_BT$)"); ax.set_ylabel("CV1 ($\\AA$)")
    ax.set_title("(e) Bias spent vs displacement achieved\norange=raw, red=clipped")
    ax.grid(alpha=0.25)

    # (f) FES along CV1 from the unbiased ensemble
    ax = fig.add_subplot(gs[1, 2])
    cv_un = np.concatenate([np.asarray(t["cv"]) for t in t_raw + t_clip
                            if t["policy"] == "unbiased"])
    hist, edges = np.histogram(cv_un, bins=40, density=True)
    ctr = 0.5 * (edges[:-1] + edges[1:])
    ok = hist > 0
    F = -KBT * np.log(hist[ok]); F -= F.min()
    ax.plot(ctr[ok], F / KBT, "-o", ms=3, color="#2471a3")
    ax.set_xlabel("CV1 ($\\AA$)"); ax.set_ylabel("$F$ ($k_BT$)")
    ax.set_title("(f) Free energy from unbiased MD\nonly the bound well is sampled\n"
                 "(cannot reach the barrier — hence biasing)")
    ax.grid(alpha=0.25)

    fig.suptitle("Figure 7 — CV1 (Mg-P distance) and transition paths: "
                 "the phosphate does not actually reach the unbound state",
                 fontweight="bold", y=0.99)
    out = os.path.join(FIGDIR, "fig7_cv1_paths.png")
    fig.savefig(out); plt.close(fig)
    print("wrote", out)


# ============================================================
# PCA helpers
# ============================================================
def kabsch(P, Q):
    """Rotate P onto Q (both (N,3), centred). Returns rotated P."""
    C = P.T @ Q
    V, S, Wt = np.linalg.svd(C)
    d = np.sign(np.linalg.det(V @ Wt))
    D = np.diag([1.0, 1.0, d])
    return P @ (V @ D @ Wt)


def superpose(xyz, ref_mask):
    """Remove rigid-body motion using only atoms in ref_mask."""
    out = np.empty_like(xyz)
    ref = xyz[0][ref_mask] - xyz[0][ref_mask].mean(0)
    for i, fr in enumerate(xyz):
        c = fr[ref_mask].mean(0)
        sh = fr - c
        R_from = sh[ref_mask]
        C = R_from.T @ ref
        V, S, Wt = np.linalg.svd(C)
        d = np.sign(np.linalg.det(V @ Wt))
        R = V @ np.diag([1.0, 1.0, d]) @ Wt
        out[i] = sh @ R
    return out


# ============================================================
# FIG 8 — PCA of the pocket ensemble
# ============================================================
def fig8():
    e = np.load(os.path.join(HERE, "protein_fisher_ensemble.npz"), allow_pickle=True)
    xyz = e["xyz"].astype(float)          # (41, 264, 3), Angstrom
    mgp = e["mgp"].astype(float)          # (41,)
    names = [str(x) for x in e["cand_names"]]
    idx = e["cand_indices"]

    prot = np.array([":" in n for n in names])       # protein atoms (exclude LIG Mg/P)
    xyz_al = superpose(xyz, prot)

    # PCA on protein pocket atoms only -> does the PROTEIN respond to Pi release?
    X = xyz_al[:, prot, :].reshape(len(xyz), -1)
    X = X - X.mean(0)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    var = S ** 2 / (len(X) - 1)
    evr = var / var.sum()
    PC = U * S                                        # scores (41, k)

    fig = plt.figure(figsize=(12.5, 7.2))
    gs = fig.add_gridspec(2, 3, hspace=0.38, wspace=0.30)

    # (a) scree
    ax = fig.add_subplot(gs[0, 0])
    k = 10
    ax.bar(np.arange(1, k + 1), evr[:k] * 100, color="#34495e")
    ax.plot(np.arange(1, k + 1), np.cumsum(evr[:k]) * 100, "-o", ms=4, color="#e67e22")
    ax.set_xlabel("principal component"); ax.set_ylabel("variance explained (%)")
    ax.set_title(f"(a) Scree — PC1={evr[0]*100:.1f}%, "
                 f"PC1-2={evr[:2].sum()*100:.1f}%")
    ax.grid(alpha=0.25, axis="y")

    # (b) PC1-PC2 coloured by Mg-P, path ordered by release coordinate
    ax = fig.add_subplot(gs[0, 1])
    order = np.argsort(mgp)
    pts = PC[order][:, :2]
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(segs, cmap="plasma", lw=1.4,
                        array=mgp[order][:-1], alpha=0.7)
    ax.add_collection(lc)
    sc = ax.scatter(PC[:, 0], PC[:, 1], c=mgp, cmap="plasma", s=46,
                    edgecolor="k", lw=0.4, zorder=3)
    plt.colorbar(sc, ax=ax, label="Mg-P ($\\AA$)", pad=0.01)
    ax.set_xlabel(f"PC1 ({evr[0]*100:.1f}%)"); ax.set_ylabel(f"PC2 ({evr[1]*100:.1f}%)")
    ax.set_title("(b) Pocket conformational space\n(path ordered by Mg-P, not by time)")

    # (c) PC1 vs Mg-P
    ax = fig.add_subplot(gs[0, 2])
    r_p, p_p = pearsonr(PC[:, 0], mgp)
    r_s, p_s = spearmanr(PC[:, 0], mgp)
    ax.scatter(mgp, PC[:, 0], c=mgp, cmap="plasma", s=46, edgecolor="k", lw=0.4)
    z = np.polyfit(mgp, PC[:, 0], 1)
    xx = np.linspace(mgp.min(), mgp.max(), 50)
    ax.plot(xx, np.polyval(z, xx), "k--", lw=1.2)
    ax.axvspan(0, BOUND_MAX, color="#3498db", alpha=0.10, lw=0)
    ax.axvspan(UNBOUND_MIN, 9, color="#27ae60", alpha=0.10, lw=0)
    ax.set_xlim(3, 9)
    ax.set_xlabel("Mg-P ($\\AA$)"); ax.set_ylabel("PC1 score")
    ax.set_title(f"(c) Does the protein track Pi release?\n"
                 f"Pearson r={r_p:+.2f} (p={p_p:.1e}), Spearman $\\rho$={r_s:+.2f}")
    ax.grid(alpha=0.25)

    # (d) per-residue PC1 loading
    ax = fig.add_subplot(gs[1, :2])
    load = Vt[0].reshape(-1, 3)
    disp = np.linalg.norm(load, axis=1)              # per-atom |PC1 loading|
    pnames = [n for n in names if ":" in n]
    res_of = [n.split(":")[0] for n in pnames]
    uniq = []
    for r in res_of:
        if r not in uniq:
            uniq.append(r)
    rms = np.array([np.sqrt(np.mean(disp[[i for i, rr in enumerate(res_of)
                                          if rr == r]] ** 2)) for r in uniq])
    # order by residue number where possible
    def rnum(r):
        d = "".join(ch for ch in r if ch.isdigit())
        return int(d) if d else 9999
    o = np.argsort([rnum(r) for r in uniq])
    uniq_o = [uniq[i] for i in o]; rms_o = rms[o]

    def region(r):
        n = rnum(r)
        if 10 <= n <= 17:  return "#e74c3c"   # P-loop
        if 30 <= n <= 38:  return "#f39c12"   # Switch I
        if 56 <= n <= 65:  return "#8e44ad"   # Switch II / DxxG
        if n >= 780:       return "#16a085"   # GDP
        return "#7f8c8d"
    cols = [region(r) for r in uniq_o]
    ax.bar(np.arange(len(uniq_o)), rms_o, color=cols)
    ax.set_xticks(np.arange(len(uniq_o)))
    ax.set_xticklabels(uniq_o, rotation=90, fontsize=6.5)
    ax.set_ylabel("RMS PC1 loading")
    ax.set_title("(d) Which residues move along PC1\n"
                 "red=P-loop(10-17)  orange=Switch I(30-38)  "
                 "purple=Switch II/DxxG(56-65)  teal=GDP  grey=other",
                 fontsize=8.5, pad=8)
    ax.grid(alpha=0.25, axis="y")

    # (e) caveat panel
    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    txt = [
        ("PCA VALIDITY", "bold"),
        ("", ""),
        (f"frames        : {len(xyz)}", ""),
        (f"pocket atoms  : {prot.sum()} protein", ""),
        (f"dimensions    : {3*prot.sum()}", "red"),
        (f"frames/dim    : {len(xyz)/(3*prot.sum()):.3f}", "red"),
        ("", ""),
        ("n << p by ~19x. PC1 is fit to 41", "red"),
        ("points in 786-D space, so scores", "red"),
        ("are not cross-validated and the", "red"),
        ("variance split is optimistic.", "red"),
        ("", ""),
        ("Frames come from only 2 biased", "red"),
        ("episodes, ordered here by Mg-P,", "red"),
        ("not by time -> this is a pseudo-", "red"),
        ("path, NOT a transition path.", "red"),
        ("", ""),
        ("TO FIX", "bold"),
        ("- >=20 independent episodes", ""),
        ("- bootstrap PC1 over frames", ""),
        ("- cross-validate explained var.", ""),
        ("- compare vs TICA / time-lagged", ""),
    ]
    y = 0.99
    for s, st in txt:
        ax.text(0, y, s, fontsize=7.6, va="top", family="monospace",
                fontweight="bold" if st == "bold" else "normal",
                color="#c0392b" if st == "red" else "#2c3e50")
        y -= 0.045
    ax.set_title("(e) Statistical caveats", pad=8)

    fig.suptitle("Figure 8 — PCA of the KRAS pocket along the phosphate-release "
                 "coordinate: Switch II (Gln61/Glu62-63) dominates PC1",
                 fontweight="bold", y=1.0)
    out = os.path.join(FIGDIR, "fig8_pca.png")
    fig.savefig(out); plt.close(fig)
    print("wrote", out)
    return dict(evr1=float(evr[0]), evr2=float(evr[1]),
                r_pearson=float(r_p), p_pearson=float(p_p),
                r_spearman=float(r_s), n_frames=int(len(xyz)),
                n_dims=int(3 * prot.sum()))


# ============================================================
# FIG 9 — Fisher CV selection / chemistry
# ============================================================
def fig9():
    e = np.load(os.path.join(HERE, "protein_fisher_ensemble.npz"), allow_pickle=True)
    xyz = e["xyz"].astype(float); mgp = e["mgp"].astype(float)
    names = [str(x) for x in e["cand_names"]]
    idx = list(e["cand_indices"])
    pairs = np.load(os.path.join(HERE, "md_protein_fisher_pairs.npy"))
    starts = np.load(os.path.join(HERE, "md_protein_fisher_starts.npy"))
    targets = np.load(os.path.join(HERE, "md_protein_fisher_targets.npy"))

    pos = {int(a): k for k, a in enumerate(idx)}
    lab = []
    for (i, j) in pairs:
        a = "Mg" if int(i) == 7799 else ("P" if int(i) == 7840 else names[pos[int(i)]])
        b = "Mg" if int(j) == 7799 else ("P" if int(j) == 7840 else names[pos[int(j)]])
        lab.append(f"{a}-{b}")

    fig = plt.figure(figsize=(12.5, 7.0))
    gs = fig.add_gridspec(2, 3, hspace=0.4, wspace=0.32)

    # (a) dumbbell start -> target
    ax = fig.add_subplot(gs[0, :2])
    o = np.argsort(targets - starts)
    y = np.arange(len(pairs))
    for k, ix in enumerate(o):
        c = "#27ae60" if targets[ix] > starts[ix] else "#c0392b"
        ax.plot([starts[ix], targets[ix]], [k, k], "-", color=c, lw=2, alpha=0.7)
        ax.plot(starts[ix], k, "o", color="#2471a3", ms=6)
        ax.plot(targets[ix], k, "o", color=c, ms=6)
    ax.set_yticks(y); ax.set_yticklabels([lab[i] for i in o], fontsize=7.5)
    ax.set_xlabel("pair distance ($\\AA$)")
    ax.set_title("(a) Top-15 Fisher-selected CVs: bound (blue) $\\to$ unbound target\n"
                 "green = lengthens on release, red = shortens (pocket closes in)")
    ax.grid(alpha=0.25, axis="x")

    # (b) selected pair distances vs Mg-P
    ax = fig.add_subplot(gs[0, 2])
    n_show = 6
    for k in range(n_show):
        i, j = int(pairs[k][0]), int(pairs[k][1])
        d = np.linalg.norm(xyz[:, pos[i], :] - xyz[:, pos[j], :], axis=1)
        oo = np.argsort(mgp)
        ax.plot(mgp[oo], d[oo], "-o", ms=2.5, lw=1, alpha=0.8, label=lab[k])
    ax.set_xlabel("Mg-P ($\\AA$)"); ax.set_ylabel("pair distance ($\\AA$)")
    ax.set_title(f"(b) Top-{n_show} CVs vs CV1\nare they monotonic in the release coord?")
    ax.legend(fontsize=6, ncol=1)
    ax.grid(alpha=0.25)

    # (c) correlation of each selected CV with Mg-P
    ax = fig.add_subplot(gs[1, 0])
    rs = []
    for (i, j) in pairs:
        d = np.linalg.norm(xyz[:, pos[int(i)], :] - xyz[:, pos[int(j)], :], axis=1)
        rs.append(spearmanr(d, mgp)[0])
    rs = np.array(rs)
    o2 = np.argsort(rs)
    ax.barh(np.arange(len(rs)), rs[o2],
            color=["#27ae60" if v > 0 else "#c0392b" for v in rs[o2]])
    ax.set_yticks(np.arange(len(rs))); ax.set_yticklabels([lab[i] for i in o2], fontsize=6.5)
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("Spearman $\\rho$ with Mg-P")
    ax.set_title("(c) Redundancy check\n$|\\rho|\\approx1$ = duplicates CV1")
    ax.grid(alpha=0.25, axis="x")

    # (d) Fisher J recomputed
    ax = fig.add_subplot(gs[1, 1])
    bound = mgp <= BOUND_MAX; unb = mgp >= 7.0
    J = []
    for (i, j) in pairs:
        d = np.linalg.norm(xyz[:, pos[int(i)], :] - xyz[:, pos[int(j)], :], axis=1)
        num = (d[unb].mean() - d[bound].mean()) ** 2
        den = d[unb].var() + d[bound].var()
        J.append(num / den if den > 0 else 0)
    J = np.array(J); o3 = np.argsort(J)
    ax.barh(np.arange(len(J)), J[o3], color="#8e44ad")
    ax.set_yticks(np.arange(len(J))); ax.set_yticklabels([lab[i] for i in o3], fontsize=6.5)
    ax.set_xlabel("Fisher $J$ (recomputed)")
    ax.set_title(f"(d) Discriminative power\nbound n={bound.sum()}, unbound n={unb.sum()}")
    ax.grid(alpha=0.25, axis="x")

    # (e) caveat
    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    txt = [
        ("FISHER-CV CAVEATS", "bold"),
        ("", ""),
        (f"bound frames   : {int(bound.sum())}", "red"),
        (f"unbound frames : {int(unb.sum())}", "red"),
        ("", ""),
        ("J is selected AND evaluated on", "red"),
        ("the same 41 frames -> selection", "red"),
        ("bias. The top-15 ranking is not", "red"),
        ("validated out-of-sample.", "red"),
        ("", ""),
        ("The ensemble came from biased", "red"),
        ("episodes, so 'unbound' frames are", "red"),
        ("bias-driven, not equilibrium.", "red"),
        ("", ""),
        ("Most selected pairs anchor on Mg", ""),
        ("(7799) or P (7840) -> they largely", ""),
        ("re-encode CV1 rather than add", ""),
        ("orthogonal information. Panel (c)", ""),
        ("quantifies this.", ""),
        ("", ""),
        ("TO FIX", "bold"),
        ("- nested CV for pair selection", ""),
        ("- hold-out ensemble for scoring", ""),
        ("- decorrelate: drop |rho|>0.9 vs CV1", ""),
    ]
    y = 0.99
    for s, st in txt:
        ax.text(0, y, s, fontsize=7.4, va="top", family="monospace",
                fontweight="bold" if st == "bold" else "normal",
                color="#c0392b" if st == "red" else "#2c3e50")
        y -= 0.0435
    ax.set_title("(e) Method caveats")

    fig.suptitle("Figure 9 — Multi-CV Fisher analysis: which contacts actually "
                 "encode phosphate release", fontweight="bold", y=0.99)
    out = os.path.join(FIGDIR, "fig9_fisher_chemistry.png")
    fig.savefig(out); plt.close(fig)
    print("wrote", out)
    return dict(rho=rs.tolist(), labels=lab,
                n_bound=int(bound.sum()), n_unbound=int(unb.sum()))


# ============================================================
# FIG 10 — honest performance panel
# ============================================================
def wilson(k, n, z=1.959964):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def fig10():
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2))

    # (a) claimed success rates with honest Wilson CIs
    ax = axes[0]
    claims = [("protein\nBC+DAgger", 6, 6), ("LJ13\nBC+DAgger", 10, 10),
              ("analytical\nTF v2", 157, 200)]
    for i, (nm, k, n) in enumerate(claims):
        lo, hi = wilson(k, n)
        p = k / n
        ax.errorbar(i, p, yerr=[[max(0.0, p - lo)], [max(0.0, hi - p)]], fmt="o", ms=10,
                    color="#c0392b" if n < 20 else "#27ae60", capsize=6, lw=2)
        ax.annotate(f"{k}/{n}\n[{lo:.2f}, {hi:.2f}]", (i, k / n), xytext=(12, -12),
                    textcoords="offset points", fontsize=7.5)
    ax.set_xticks(range(len(claims))); ax.set_xticklabels([c[0] for c in claims], fontsize=8)
    ax.set_xlim(-0.5, 2.9); ax.set_ylim(0.4, 1.08)
    ax.axhline(1.0, color="k", ls=":", lw=1)
    ax.set_ylabel("success rate")
    ax.set_title("(a) README claims with honest 95% Wilson CIs\n"
                 "'100%' at n=6 is consistent with 61% true")
    ax.grid(alpha=0.25, axis="y")

    # (b) what the protein data can support
    ax = axes[1]
    ax.axis("off")
    t_raw = load_trajs("protein_trajs.npz"); t_clip = load_trajs("protein_trajs_clipped.npz")
    mx_raw = max(np.asarray(t["cv"]).max() for t in t_raw if t["policy"] == "hand")
    mx_clip = max(np.asarray(t["cv"]).max() for t in t_clip if t["policy"] == "hand")
    txt = [
        ("PROTEIN EVIDENCE INVENTORY", "bold"),
        ("", ""),
        ("dataset            trajs   max CV1", ""),
        (f"protein_trajs        2+2    {mx_raw:.2f} A", "red"),
        (f"..._clipped          2+2    {mx_clip:.2f} A", "red"),
        (f"fisher_ensemble      41 fr  8.48 A", ""),
        ("", ""),
        (f"target             : {TARGET_A:.1f} A", ""),
        (f"unbound threshold  : {UNBOUND_MIN:.1f} A", ""),
        ("", ""),
        ("NOT ONE trajectory in this repo", "red"),
        ("reaches either threshold.", "red"),
        ("", ""),
        ("n=2 biased trajectories cannot", "red"),
        ("support a success rate, a pathway", "red"),
        ("claim, or a free energy.", "red"),
        ("", ""),
        ("All protein episodes also restart", "red"),
        ("from ONE minimized structure, so", "red"),
        ("n counts velocity draws, not", "red"),
        ("independent conformers.", "red"),
    ]
    y = 0.99
    for s, st in txt:
        ax.text(0, y, s, fontsize=7.6, va="top", family="monospace",
                fontweight="bold" if st == "bold" else "normal",
                color="#c0392b" if st == "red" else "#2c3e50")
        y -= 0.046
    ax.set_title("(b) What the protein data supports")

    # (c) required n
    ax = axes[2]
    ns = np.arange(2, 121)
    for p_true, col in [(0.9, "#27ae60"), (0.8, "#e67e22"), (0.7, "#c0392b")]:
        w = [wilson(int(round(p_true * n)), n)[1] - wilson(int(round(p_true * n)), n)[0]
             for n in ns]
        ax.plot(ns, w, color=col, lw=2, label=f"true p={p_true}")
    ax.axhline(0.10, color="k", ls="--", lw=1.2)
    ax.annotate("CI width 0.10", (100, 0.115), fontsize=7.5)
    for nn, c in [(6, "#c0392b"), (10, "#e67e22")]:
        ax.axvline(nn, color=c, ls=":", lw=1.5)
        ax.annotate(f"n={nn}", (nn + 1, 0.75), fontsize=7.5, color=c)
    ax.set_xlabel("episodes"); ax.set_ylabel("95% CI width")
    ax.set_title("(c) Episodes needed for a usable CI\n~140 for +/-0.05 at p=0.8")
    ax.legend(fontsize=7.5); ax.grid(alpha=0.25)

    fig.suptitle("Figure 10 — Model performance: what the current protein evidence "
                 "can and cannot support", fontweight="bold")
    fig.tight_layout()
    out = os.path.join(FIGDIR, "fig10_protein_performance.png")
    fig.savefig(out); plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    fig7()
    pca = fig8()
    fsh = fig9()
    fig10()
    with open(os.path.join(FIGDIR, "protein_analysis_stats.json"), "w") as f:
        json.dump({"pca": pca, "fisher": fsh}, f, indent=2)
    print("\nPCA:", json.dumps(pca, indent=2))

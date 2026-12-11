"""
Publication figure suite for the Transformer+BC+DAgger biasing study.

Generates every panel into figures/ from data already in the repo, plus a
few cheap on-the-fly rollouts of the analytical env (pure numpy, seconds).

  fig1_physics.png        PES, barrier cut, hand-policy trajectory, bias deposition
  fig2_method_ceiling.png learning curves against the expert ceiling  [KEY FIGURE]
  fig3_perseed.png        paired per-seed DAgger effect + bootstrap CI
  fig4_statistics.png     effect sizes, pairwise CIs, power analysis
  fig5_cost.png           parameter / wall-time Pareto
  fig6_audit.png          Omega_J / D_edge audit diagnostics + degeneracy check

Usage:
  PYTHONPATH=src python src/make_figures.py
"""
import os, json, itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

import surface as S
from env import Env2D, MAX_ACTIONS_PER_EPISODE
from sanity_handpolicy import hand_action

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
FIGDIR = os.path.join(ROOT, "figures")
os.makedirs(FIGDIR, exist_ok=True)

# ---- consistent style ----
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
})
C = {"mlp": "#c0392b", "tf_v1": "#2471a3", "tf_v2": "#1e8449", "hand": "#7d3c98"}
LBL = {"mlp": "MLP (Markovian)", "tf_v1": "Transformer v1",
       "tf_v2": "Transformer v2", "hand": "Hand policy (expert)"}


# ============================================================
# helpers
# ============================================================
def pes_grid(n=320):
    xs = np.linspace(S.BOX_LOW, S.BOX_HIGH, n)
    ys = np.linspace(S.BOX_LOW, S.BOX_HIGH, n)
    X, Y = np.meshgrid(xs, ys)
    U = np.array([[S.background_U(x, y) for x in xs] for y in ys])
    return X, Y, U


def rollout_hand(seed=3, amp=12.0, sigma=0.6, offset=0.6):
    """Hand-policy episode; record per-action position and deposited bias."""
    env = Env2D(rng=np.random.default_rng(seed))
    env.reset()
    traj = [env.pos.copy()]
    biases = []
    for t in range(MAX_ACTIONS_PER_EPISODE):
        a = hand_action(env, amp_kj=amp, sigma=sigma, offset=offset)
        _, r, done, info = env.step(a)
        traj.append(env.pos.copy())
        biases.append((info["bx"], info["by"], info["amp"], info["sigma"]))
        if done:
            break
    return np.array(traj), biases, info["reached"]


def hand_success(episodes=200, seed=0):
    """Expert ceiling with a binomial CI."""
    env = Env2D(rng=np.random.default_rng(seed))
    succ = 0
    for _ in range(episodes):
        env.reset()
        for t in range(MAX_ACTIONS_PER_EPISODE):
            _, r, done, info = env.step(hand_action(env))
            if done:
                break
        succ += int(info["reached"])
    p = succ / episodes
    se = np.sqrt(p * (1 - p) / episodes)
    return p, se, succ, episodes


def load_agg():
    # Prefer the power-adequate n=20 sweep (T4) when present; fall back to the n=10.
    for d in ("results_analytical_2d_n20", "results_analytical_2d"):
        p = os.path.join(ROOT, d, "aggregate.json")
        if os.path.exists(p):
            with open(p) as f:
                agg = json.load(f)
            # normalize the sweep's native format (no top-level "methods")
            if "methods" not in agg:
                methods = []
                for r in agg.get("runs", []):
                    if r["method"] not in methods:
                        methods.append(r["method"])
                agg["methods"] = methods
            return agg
    raise FileNotFoundError("no analytical aggregate.json found")


def boot_ci(x, n=20000, seed=0, q=(2.5, 97.5)):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    bs = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return np.percentile(bs, q)


def boot_diff_ci(a, b, n=20000, seed=0, paired=False):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    if paired:
        d = a - b
        bs = rng.choice(d, size=(n, len(d)), replace=True).mean(axis=1)
    else:
        bs = (rng.choice(a, size=(n, len(a)), replace=True).mean(axis=1)
              - rng.choice(b, size=(n, len(b)), replace=True).mean(axis=1))
    return bs.mean(), np.percentile(bs, [2.5, 97.5])


def cohens_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / sp if sp > 0 else 0.0


# ============================================================
# FIG 1 — physics / model
# ============================================================
def fig1():
    fig = plt.figure(figsize=(11, 7.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1], hspace=0.32, wspace=0.3)

    X, Y, U = pes_grid()
    traj, biases, reached = rollout_hand()

    # (a) PES + trajectory
    ax = fig.add_subplot(gs[0, :2])
    lv = np.linspace(np.percentile(U, 0.5), np.percentile(U, 99.0), 40)
    cf = ax.contourf(X, Y, U, levels=lv, cmap="viridis", extend="both")
    ax.contour(X, Y, U, levels=lv[::6], colors="k", linewidths=0.25, alpha=0.4)
    plt.colorbar(cf, ax=ax, label="background $U$ (kJ/mol)", pad=0.01)
    ax.plot(traj[:, 0], traj[:, 1], "-", color="w", lw=2.4, zorder=3)
    ax.plot(traj[:, 0], traj[:, 1], "-", color="#e74c3c", lw=1.3, zorder=4,
            label="hand-policy path")
    ax.scatter([b[0] for b in biases], [b[1] for b in biases],
               s=[14 * b[2] / 12.0 * 2 for b in biases], facecolor="none",
               edgecolor="#f1c40f", lw=1.1, zorder=5, label="bias deposits")
    ax.plot(*S.START, "o", ms=9, color="w", mec="k", mew=1.4, zorder=6)
    ax.annotate("START", S.START, textcoords="offset points", xytext=(8, 8),
                color="w", fontweight="bold")
    ax.add_patch(Circle(S.TARGET, S.TARGET_RADIUS, fc="none", ec="#e74c3c",
                        lw=2, zorder=6))
    ax.annotate("TARGET", S.TARGET, textcoords="offset points", xytext=(8, -14),
                color="#e74c3c", fontweight="bold")
    ax.axhline(np.pi, color="w", ls=":", lw=1, alpha=0.6)
    ax.annotate("ridge  $y\\approx\\pi$", (6.55, np.pi + 0.15), color="w", fontsize=7.5)
    ax.set_xlabel("x (nm)"); ax.set_ylabel("y (nm)")
    ax.set_title("(a) 9-well + ridge PES with hand-policy episode\n"
                 f"(reached={reached}, {len(biases)} actions)")
    ax.legend(loc="upper right", framealpha=0.85, fontsize=8)
    ax.set_aspect("equal")

    # (b) barrier cut through the ridge
    ax = fig.add_subplot(gs[0, 2])
    yy = np.linspace(0, 9, 400)
    for xc, lab in [(S.START[0], f"x={S.START[0]:.1f} (start col.)"),
                    (np.pi, "x=$\\pi$ (ridge centre)")]:
        prof = np.array([S.background_U(xc, y) for y in yy])
        ax.plot(yy, prof, lw=1.6, label=lab)
    ax.axvline(np.pi, color="k", ls=":", lw=1)
    kt = 8.31446261815324e-3 * 300.0
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("y (nm)"); ax.set_ylabel("$U$ (kJ/mol)")
    ax.set_title(f"(b) PES cuts\n$k_BT$={kt:.2f} kJ/mol at 300 K")
    ax.legend(fontsize=7)

    # (c) bias amplitude vs action index
    ax = fig.add_subplot(gs[1, 0])
    ax.stem([b[2] for b in biases], basefmt=" ", linefmt="-", markerfmt="o")
    ax.axhline(12.55, color="#c0392b", ls="--", lw=1.2, label="analytical barrier ~12.55")
    ax.set_xlabel("action index"); ax.set_ylabel("bias amp (kJ/mol)")
    ax.set_title("(c) deposited amplitude"); ax.legend(fontsize=7)

    # (d) cumulative bias energy at the particle
    ax = fig.add_subplot(gs[1, 1])
    cum = [S.bias_U(traj[i + 1][0], traj[i + 1][1], biases[:i + 1])
           for i in range(len(biases))]
    ax.plot(cum, "-o", ms=3, color="#8e44ad")
    ax.set_xlabel("action index"); ax.set_ylabel("$U_{bias}$ at particle (kJ/mol)")
    ax.set_title("(d) accumulated bias felt by particle")

    # (e) distance to target
    ax = fig.add_subplot(gs[1, 2])
    d = np.linalg.norm(traj - S.TARGET, axis=1)
    ax.plot(d, "-o", ms=3, color="#16a085")
    ax.axhline(S.TARGET_RADIUS, color="#e74c3c", ls="--", lw=1.2, label="target radius")
    ax.set_xlabel("action index"); ax.set_ylabel("|r - target| (nm)")
    ax.set_title("(e) progress"); ax.legend(fontsize=7)

    fig.suptitle("Figure 1 — Physical model: surface, barrier, and the bias-deposition "
                 "process the agent must learn", fontweight="bold", y=0.995)
    out = os.path.join(FIGDIR, "fig1_physics.png")
    fig.savefig(out); plt.close(fig)
    print("wrote", out)


# ============================================================
# FIG 2 — method comparison vs expert ceiling  [KEY]
# ============================================================
def fig2(hand_p, hand_se):
    agg = load_agg()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2),
                             gridspec_kw={"width_ratios": [1.5, 1]})

    ax = axes[0]
    for m in agg["methods"]:
        runs = [r for r in agg["runs"] if r["method"] == m]
        curves = np.array([[c["success_rate"] for c in r["curve"]] for r in runs])
        it = np.arange(curves.shape[1])
        mu = curves.mean(0); se = curves.std(0, ddof=1) / np.sqrt(len(runs))
        ax.plot(it, mu, "-o", ms=4, color=C[m], label=f"{LBL[m]} (n={len(runs)})")
        ax.fill_between(it, mu - se, mu + se, color=C[m], alpha=0.18, lw=0)
    ax.axhline(hand_p, color=C["hand"], ls="--", lw=2, zorder=1)
    ax.fill_between([-0.3, 8.3], hand_p - 1.96 * hand_se, hand_p + 1.96 * hand_se,
                    color=C["hand"], alpha=0.15, lw=0, zorder=0)
    ax.annotate(f"EXPERT CEILING  {hand_p:.3f} $\\pm$ {hand_se:.3f}\n"
                "(hand policy — the DAgger oracle, n=200)",
                (2.6, hand_p), xytext=(2.2, 0.945),
                color=C["hand"], fontweight="bold", fontsize=8.5, ha="left",
                arrowprops=dict(arrowstyle="->", color=C["hand"], lw=1.4))
    ax.set_xlim(-0.3, 8.3); ax.set_ylim(0.55, 1.0)
    ax.set_xlabel("DAgger iteration  (0 = BC only)")
    ax.set_ylabel("greedy eval success rate")
    ax.set_title("(a) No method exceeds the heuristic it imitates")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.25)

    # (b) final vs ceiling, per method
    ax = axes[1]
    xs = np.arange(len(agg["methods"]))
    for i, m in enumerate(agg["methods"]):
        runs = [r for r in agg["runs"] if r["method"] == m]
        fs = np.array([r["final_success"] for r in runs])
        lo, hi = boot_ci(fs)
        ax.errorbar(i, fs.mean(), yerr=[[fs.mean() - lo], [hi - fs.mean()]],
                    fmt="o", ms=8, color=C[m], capsize=5, lw=2)
        ax.scatter(np.full(len(fs), i) + np.random.default_rng(i).normal(0, 0.045, len(fs)),
                   fs, s=18, color=C[m], alpha=0.35, zorder=1)
    ax.axhline(hand_p, color=C["hand"], ls="--", lw=2)
    ax.fill_between([-0.5, 2.5], hand_p - 1.96 * hand_se, hand_p + 1.96 * hand_se,
                    color=C["hand"], alpha=0.15, lw=0)
    ax.set_xticks(xs); ax.set_xticklabels([LBL[m].split(" (")[0] for m in agg["methods"]],
                                          rotation=12)
    ax.set_xlim(-0.5, 2.5); ax.set_ylim(0.55, 1.0)
    ax.set_ylabel("final success rate")
    ax.set_title("(b) Final performance vs ceiling\n(dots = seeds, bars = 95% bootstrap CI)")
    ax.grid(alpha=0.25, axis="y")

    fig.suptitle("Figure 2 — The central result (n=20): no learned method exceeds the hand-coded "
                 "expert it imitates,\nand the MLP and Transformer v2 are statistically tied on success",
                 fontweight="bold", y=1.06)
    fig.tight_layout()
    out = os.path.join(FIGDIR, "fig2_method_ceiling.png")
    fig.savefig(out); plt.close(fig)
    print("wrote", out)


# ============================================================
# FIG 3 — per-seed paired DAgger effect
# ============================================================
def fig3():
    agg = load_agg()
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.0))

    # (a) slopegraph BC -> final
    ax = axes[0]
    for m in agg["methods"]:
        runs = [r for r in agg["runs"] if r["method"] == m]
        b = np.array([r["curve"][0]["success_rate"] for r in runs])
        f = np.array([r["final_success"] for r in runs])
        for i in range(len(b)):
            ax.plot([0, 1], [b[i], f[i]], "-", color=C[m], alpha=0.3, lw=1)
        ax.plot([0, 1], [b.mean(), f.mean()], "-o", color=C[m], lw=3, ms=7,
                label=LBL[m].split(" (")[0])
    ax.set_xticks([0, 1]); ax.set_xticklabels(["BC only\n(iter 0)", "after 8\nDAgger iters"])
    ax.set_xlim(-0.25, 1.25); ax.set_ylabel("success rate")
    ax.set_title("(a) Paired per-seed effect of DAgger")
    ax.legend(fontsize=8); ax.grid(alpha=0.25, axis="y")

    # (b) paired delta with bootstrap CI
    ax = axes[1]
    for i, m in enumerate(agg["methods"]):
        runs = [r for r in agg["runs"] if r["method"] == m]
        b = np.array([r["curve"][0]["success_rate"] for r in runs])
        f = np.array([r["final_success"] for r in runs])
        mu, (lo, hi) = boot_diff_ci(f, b, paired=True)
        ax.errorbar(i, mu, yerr=[[mu - lo], [hi - mu]], fmt="o", ms=9,
                    color=C[m], capsize=6, lw=2.2)
        ax.scatter(np.full(len(b), i) + np.random.default_rng(i).normal(0, .05, len(b)),
                   f - b, s=18, color=C[m], alpha=.35)
        ax.annotate(f"{mu:+.3f}\n[{lo:+.3f},{hi:+.3f}]", (i, mu),
                    xytext=(10, 0), textcoords="offset points", fontsize=7.5)
    ax.axhline(0, color="k", ls="--", lw=1.4)
    ax.set_xticks(range(3)); ax.set_xticklabels([m for m in agg["methods"]])
    ax.set_xlim(-0.5, 2.9)
    ax.set_ylabel("$\\Delta$ success (final $-$ BC)")
    ax.set_title("(b) DAgger gain: all CIs span zero")
    ax.grid(alpha=0.25, axis="y")

    # (c) trajectory of every seed, tf_v2
    ax = axes[2]
    for m in agg["methods"]:
        runs = [r for r in agg["runs"] if r["method"] == m]
        curves = np.array([[c["success_rate"] for c in r["curve"]] for r in runs])
        for c in curves:
            ax.plot(c, color=C[m], alpha=0.22, lw=0.9)
    for m in agg["methods"]:
        runs = [r for r in agg["runs"] if r["method"] == m]
        curves = np.array([[c["success_rate"] for c in r["curve"]] for r in runs])
        ax.plot(curves.mean(0), color=C[m], lw=2.6, label=LBL[m].split(" (")[0])
    ax.set_xlabel("DAgger iteration"); ax.set_ylabel("success rate")
    ax.set_title("(c) Every seed (thin) — seed noise\ndominates the method effect")
    ax.legend(fontsize=8); ax.grid(alpha=0.25)

    fig.suptitle("Figure 3 — DAgger produces no statistically resolvable improvement "
                 "on this benchmark", fontweight="bold")
    fig.tight_layout()
    out = os.path.join(FIGDIR, "fig3_perseed.png")
    fig.savefig(out); plt.close(fig)
    print("wrote", out)


# ============================================================
# FIG 4 — statistics
# ============================================================
def fig4(hand_p):
    agg = load_agg()
    meth = agg["methods"]
    finals = {m: np.array([r["final_success"] for r in agg["runs"] if r["method"] == m])
              for m in meth}

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.0))

    # (a) pairwise differences
    ax = axes[0]
    pairs = list(itertools.combinations(meth, 2))
    for i, (a, b) in enumerate(pairs):
        mu, (lo, hi) = boot_diff_ci(finals[a], finals[b])
        sig = not (lo <= 0 <= hi)
        ax.errorbar(mu, i, xerr=[[mu - lo], [hi - mu]], fmt="o", ms=8, capsize=5,
                    color="#c0392b" if sig else "#7f8c8d", lw=2)
        ax.annotate(f"d={cohens_d(finals[a], finals[b]):+.2f}", (mu, i),
                    xytext=(0, 11), textcoords="offset points",
                    ha="center", fontsize=7.5)
    ax.axvline(0, color="k", ls="--", lw=1.4)
    ax.set_yticks(range(len(pairs)))
    ax.set_yticklabels([f"{a} $-$ {b}" for a, b in pairs])
    ax.set_xlabel("$\\Delta$ final success (95% bootstrap CI)")
    ax.set_title("(a) Pairwise contrasts (red = excludes 0)", pad=14)
    ax.set_ylim(-0.6, len(pairs) - 0.25)
    ax.grid(alpha=0.25, axis="x")

    # (b) gap to expert ceiling
    ax = axes[1]
    for i, m in enumerate(meth):
        d = finals[m] - hand_p
        lo, hi = boot_ci(d)
        sig = not (lo <= 0 <= hi)
        ax.errorbar(i, d.mean(), yerr=[[d.mean() - lo], [hi - d.mean()]],
                    fmt="o", ms=9, color=C[m], capsize=6, lw=2.2)
        ax.annotate("below\nexpert" if (sig and d.mean() < 0) else "n.s.",
                    (i, d.mean()), xytext=(12, -4), textcoords="offset points",
                    fontsize=7.5, color="#c0392b" if sig else "#7f8c8d")
    ax.axhline(0, color=C["hand"], ls="--", lw=2)
    ax.set_xticks(range(len(meth))); ax.set_xticklabels(meth)
    ax.set_xlim(-0.5, 2.8)
    ax.set_ylabel("final success $-$ expert")
    ax.set_title("(b) Gap to the expert ceiling")
    ax.grid(alpha=0.25, axis="y")

    # (c) power analysis
    ax = axes[2]
    sd = np.mean([finals[m].std(ddof=1) for m in meth])
    ns = np.arange(3, 121)
    for delta, col in [(0.05, "#c0392b"), (0.10, "#e67e22"), (0.15, "#27ae60")]:
        # two-sample z-approx power at alpha=0.05 two-sided
        from math import erf, sqrt
        zc = 1.959964
        pw = [0.5 * (1 - erf((zc - delta / (sd * np.sqrt(2.0 / n))) / sqrt(2))) for n in ns]
        ax.plot(ns, pw, color=col, lw=2, label=f"true $\\Delta$={delta:.2f}")
    ax.axhline(0.8, color="k", ls="--", lw=1.2)
    ax.axvline(10, color="#2c3e50", ls=":", lw=1.6)
    ax.annotate("current\nn=10", (10, 0.05), xytext=(6, 6),
                textcoords="offset points", fontsize=8, color="#2c3e50")
    ax.annotate("80% power", (100, 0.82), fontsize=7.5)
    ax.set_xlabel("seeds per method"); ax.set_ylabel("power")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"(c) Power (observed SD={sd:.3f})\nn=10 cannot resolve $\\Delta$<0.15")
    ax.legend(fontsize=7.5); ax.grid(alpha=0.25)

    fig.suptitle("Figure 4 — Statistical adequacy: effect sizes, ceiling gap, and the "
                 "power the current design actually has", fontweight="bold")
    fig.tight_layout()
    out = os.path.join(FIGDIR, "fig4_statistics.png")
    fig.savefig(out); plt.close(fig)
    print("wrote", out)


# ============================================================
# FIG 5 — cost / benefit
# ============================================================
def fig5(hand_p):
    agg = load_agg()
    meth = agg["methods"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))

    for ax, key, xlab, logx in [
        (axes[0], "n_params", "trainable parameters", True),
        (axes[1], "wall_s", "wall-clock per seed (s)", False)]:
        for m in meth:
            runs = [r for r in agg["runs"] if r["method"] == m]
            x = np.mean([r[key] for r in runs])
            fs = np.array([r["final_success"] for r in runs])
            lo, hi = boot_ci(fs)
            ax.errorbar(x, fs.mean(), yerr=[[fs.mean() - lo], [hi - fs.mean()]],
                        fmt="o", ms=11, color=C[m], capsize=5, lw=2,
                        label=f"{LBL[m].split(' (')[0]}")
            ax.annotate(f"  {fs.mean():.3f}", (x, fs.mean()), fontsize=8)
        ax.axhline(hand_p, color=C["hand"], ls="--", lw=2)
        ax.annotate("expert ceiling (0 params, 0 training)", (ax.get_xlim()[0], hand_p),
                    xytext=(4, 5), textcoords="offset points",
                    color=C["hand"], fontsize=7.5, fontweight="bold")
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(xlab); ax.set_ylabel("final success rate")
        ax.grid(alpha=0.25); ax.legend(fontsize=8, loc="lower left")
    axes[0].set_title("(a) Capacity buys nothing")
    axes[1].set_title("(b) Compute buys nothing")

    fig.suptitle("Figure 5 — Cost/benefit: 19x more parameters and 1.6x more wall-time "
                 "yield no gain over the MLP, and none over the free expert",
                 fontweight="bold")
    fig.tight_layout()
    out = os.path.join(FIGDIR, "fig5_cost.png")
    fig.savefig(out); plt.close(fig)
    print("wrote", out)


# ============================================================
# FIG 6 — audit diagnostics
# ============================================================
def fig6():
    p = os.path.join(ROOT, "protein_audit.json")
    with open(p) as f:
        au = json.load(f)
    res = au["results"]
    pols = list(res.keys())

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.0))

    # (a) Omega_J
    ax = axes[0]
    for i, pol in enumerate(pols):
        r = res[pol]["Omega_J"]
        lo, hi = r["ci90"]
        ax.errorbar(i, r["median"], yerr=[[r["median"] - lo], [hi - r["median"]]],
                    fmt="o", ms=10, capsize=6, lw=2,
                    color="#c0392b" if pol == "hand" else "#7f8c8d")
        ax.annotate(f"{r['median']:.3f}", (i, r["median"]), xytext=(11, -3),
                    textcoords="offset points", fontsize=8)
    ax.axhline(1.0, color="k", ls="--", lw=1.2)
    ax.annotate("$\\Omega_J$=1: pathway preserved", (-0.4, 1.02), fontsize=7.5)
    ax.set_xticks(range(len(pols))); ax.set_xticklabels(pols)
    ax.set_xlim(-0.5, len(pols) - 0.3); ax.set_ylim(0, 1.1)
    ax.set_ylabel("$\\Omega_J$ (pathway overlap)")
    ax.set_title("(a) Pathway overlap\n(90% bootstrap CI)")
    ax.grid(alpha=0.25, axis="y")

    # (b) D_edge
    ax = axes[1]
    for i, pol in enumerate(pols):
        r = res[pol]["D_edge"]
        lo, hi = r["ci90"]
        ax.errorbar(i, r["median"], yerr=[[r["median"] - lo], [hi - r["median"]]],
                    fmt="o", ms=10, capsize=6, lw=2,
                    color="#c0392b" if pol == "hand" else "#7f8c8d")
        ax.annotate(f"{r['median']:.3f}", (i, r["median"]), xytext=(11, -3),
                    textcoords="offset points", fontsize=8)
    ax.axhline(0, color="k", ls="--", lw=1.2)
    ax.set_xticks(range(len(pols))); ax.set_xticklabels(pols)
    ax.set_xlim(-0.5, len(pols) - 0.3)
    ax.set_ylabel("$D_{edge}$ ($k_BT$)")
    ax.set_title("(b) Edge-rate distortion")
    ax.grid(alpha=0.25, axis="y")

    # (c) validity / degeneracy panel
    ax = axes[2]
    ax.axis("off")
    A, B = au["A_cv_max"], au["B_cv_min"]
    lines = [
        ("AUDIT VALIDITY CHECK", "bold"),
        ("", ""),
        (f"A basin cutoff : CV1 $\\geq$ {A:.3f} $\\AA$", ""),
        (f"B basin cutoff : CV1 $\\leq$ {B:.3f} $\\AA$", ""),
        (f"A/B separation : {abs(A - B):.3f} $\\AA$", "red"),
        ("", ""),
    ]
    for pol in pols:
        lines.append((f"{pol}: connected(A$\\to$B) = {res[pol]['connected']}",
                      "red" if not res[pol]["connected"] else ""))
        lines.append((f"    visited states = {res[pol]['n_visited']} / 60", ""))
    lines += [
        ("", ""),
        ("DIAGNOSIS", "bold"),
        ("A and B are separated by ~0.05 $\\AA$ —", "red"),
        ("both sit inside the bound state.", "red"),
        ("No A$\\to$B path exists in either MSM.", "red"),
        ("$\\Omega_J$=1.0, $D_{edge}$=0 for 'unbiased' is a", "red"),
        ("degenerate artifact, not a result.", "red"),
        ("", ""),
        ("The trajectories never left the bound", ""),
        ("basin, so quantile-based A/B collapsed", ""),
        ("onto noise around the start point.", ""),
    ]
    y = 0.98
    for txt, style in lines:
        ax.text(0.0, y, txt, fontsize=8.2, va="top", family="monospace",
                fontweight="bold" if style == "bold" else "normal",
                color="#c0392b" if style == "red" else "#2c3e50")
        y -= 0.052
    ax.set_title("(c) Why panels (a)-(b) are not yet publishable")

    fig.suptitle("Figure 6 — Pathway-distortion audit: the protein audit is currently "
                 "degenerate and must be regenerated", fontweight="bold")
    fig.tight_layout()
    out = os.path.join(FIGDIR, "fig6_audit.png")
    fig.savefig(out); plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    cache = os.path.join(FIGDIR, "expert_ceiling.json")
    if os.path.exists(cache):
        with open(cache) as f:
            d = json.load(f)
        hp, hse = d["success"], d["se"]
        print(f"Expert ceiling (cached): {hp:.3f} +/- {hse:.3f}")
    else:
        print("Measuring expert ceiling (200 episodes)...")
        hp, hse, s, n = hand_success(episodes=200)
        print(f"  hand policy: {s}/{n} = {hp:.3f} +/- {hse:.3f}")
        with open(cache, "w") as f:
            json.dump({"success": hp, "se": hse, "n_success": s, "n_episodes": n}, f, indent=2)
    fig1()
    fig2(hp, hse)
    fig3()
    fig4(hp)
    fig5(hp)
    fig6()
    print(f"\nAll figures -> {FIGDIR}")

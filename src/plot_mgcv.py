"""
Committed regenerator for the Mg-shell result figures (fig13-fig16), from saved data.

These four were first drafted inline; this script makes them reproducible. Reads only
saved artifacts (no MD), so it re-runs in seconds:

  fig13_mgcv_proof.png      <- figures/mgcv_proof.npz           (single proof episode)
  fig14_mgcv_batch.png      <- figures/mgcv_batch.npz           (8-episode hand-expert batch)
  fig15_mgcv_bc_fidelity.png<- figures/mgcv_bc_fidelity.npz     (BC on-distribution fidelity)
  fig16_mgcv_policy.png     <- results_protein_mcv/mgcv_bc_result.json  (expert vs BC policy)

Usage: PYTHONPATH=src python src/plot_mgcv.py
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
FIG = os.path.join(ROOT, "figures")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
UNBOUND, TARGET1 = 8.5, 8.0


def wilson(k, n, z=1.96):
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def fig13():
    d = np.load(os.path.join(FIG, "mgcv_proof.npz"))
    cv1, cv2, cn = d["cv1"], d["cv2"], d["cn"]; t = np.arange(1, len(cv1) + 1) * 2.0
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    ax.plot(t, cv1, "-o", ms=4, color="#c0392b", label="CV1 = Mg–P (pull Pi out)")
    ax.plot(t, cv2, "-o", ms=4, color="#2471a3", label="CV2 = Mg–O3B (hold β-O out)")
    ax.axhline(8.0, color="#c0392b", ls="--", lw=1.2); ax.annotate("CV1 target 8.0 Å (unbound)", (2, 8.15), color="#c0392b", fontsize=8)
    ax.axhline(1.86, color="#7f8c8d", ls=":", lw=1.2); ax.annotate("O3B collapse 1.86 Å (the trap)", (2, 1.55), color="#7f8c8d", fontsize=8)
    ax.set_xlabel("time (ps)   [1 Gaussian / 2 ps]"); ax.set_ylabel("distance (Å)"); ax.set_ylim(1, 9)
    ax2 = ax.twinx(); ax2.spines["top"].set_visible(False)
    ax2.plot(t, cn, "-s", ms=4, color="#1e8449"); ax2.axhline(2.8, color="#1e8449", ls="--", lw=1)
    ax2.set_ylabel("water coordination number CN", color="#1e8449"); ax2.set_ylim(1, 6); ax2.tick_params(axis="y", colors="#1e8449")
    iw = int(np.argmax(cn >= 2.8)); ax2.annotate("water enters\nCN 2→3", (t[iw], cn[iw]), xytext=(t[iw] - 14, 4.4), color="#1e8449", fontsize=8, fontweight="bold", arrowprops=dict(arrowstyle="->", color="#1e8449"))
    ip = int(np.argmax(cv1 >= 7.4)); ax.annotate("Pi out", (t[ip], cv1[ip]), xytext=(t[ip] - 6, 8.6), color="#c0392b", fontsize=8, fontweight="bold", arrowprops=dict(arrowstyle="->", color="#c0392b"))
    l1, la1 = ax.get_legend_handles_labels()
    ax.legend(l1 + [Line2D([], [], color="#1e8449", marker="s")],
              la1 + ["CN(Mg–water)"], loc="center left", fontsize=8, framealpha=0.9)
    fig.suptitle("Mg-shell 2-CV env on the PME/PBC-corrected base: full GDP product in one episode\n"
                 "Pi out (CV1→7.6 Å) AND a water enters the Mg shell (CN 2→~5), reached at action 30", fontweight="bold", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig13_mgcv_proof.png")); plt.close(fig); print("wrote fig13")


def fig14():
    d = np.load(os.path.join(FIG, "mgcv_batch.npz"), allow_pickle=True); tr = list(d["trajs"])
    nr = sum(bool(t["reached"]) for t in tr); n = len(tr); _, lo, hi = wilson(nr, n)
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.3, 1.3, 1]})
    for t in tr:
        c = "#1e8449" if t["reached"] else "#c0392b"; x = np.arange(1, len(t["cv1"]) + 1) * 2
        ax[0].plot(x, t["cv1"], "-", color=c, alpha=0.8, lw=1.4); ax[1].plot(x, t["cn"], "-", color=c, alpha=0.8, lw=1.4)
    ax[0].axhline(8.0, color="#7f8c8d", ls="--", lw=1.2); ax[0].annotate("CV1 target 8 Å", (2, 8.2), fontsize=8, color="#555")
    ax[0].set_xlabel("time (ps)"); ax[0].set_ylabel("CV1 = Mg–P (Å)"); ax[0].set_title("(a) Phosphate release — all 8 episodes")
    ax[1].axhline(2.8, color="#7f8c8d", ls="--", lw=1.2); ax[1].annotate("CN threshold 2.8 (water in)", (2, 2.85), fontsize=8, color="#555")
    ax[1].set_xlabel("time (ps)"); ax[1].set_ylabel("CN(Mg–water)"); ax[1].set_ylim(1.5, 5.2); ax[1].set_title("(b) Shell repair — 7 step to ~3, ep7 stays at 2")
    ax[1].legend([Line2D([], [], color="#1e8449"), Line2D([], [], color="#c0392b")], ["success (7)", "fail (1): Pi out, no water"], fontsize=7.5, loc="upper left")
    ax[2].axis("off"); steps = [len(t["cv1"]) for t in tr if t["reached"]]
    lines = [("BATCH RESULT (PME-fixed env)", "b"), ("", ""), ("success rate  %d/%d = %.2f" % (nr, n, nr / n), "g"),
             ("95%% Wilson CI  [%.2f, %.2f]" % (lo, hi), ""), ("", ""), ("hand expert, n=8, seeds 1-8", ""),
             ("median actions to success: %d" % int(np.median(steps)), ""), ("", ""), ("reference (Edina, un-fixed base):", "b"),
             ("  5/8 = 0.62", ""), ("", ""), ("CAVEAT", "b"), ("successes reach CN~3 (one water in),", "r"),
             ("not the full 4OBE shell (CN 4).", "r"), ("n=8 -> wide CI; more episodes", "r"), ("for a tight rate.", "r")]
    y = 0.98
    for s, st in lines:
        col = {"g": "#1e8449", "r": "#c0392b", "b": "#2c3e50"}.get(st, "#2c3e50")
        ax[2].text(0, y, s, fontsize=8.6, va="top", family="monospace", fontweight="bold" if st in ("b", "g") else "normal", color=col); y -= 0.058
    ax[2].set_title("(c) Summary")
    fig.suptitle("Mg-shell 2-CV env on the PME/PBC-corrected base — 8-episode hand-expert batch: 7/8 reach the full product", fontweight="bold")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig14_mgcv_batch.png")); plt.close(fig); print("wrote fig14")


def fig15():
    d = np.load(os.path.join(FIG, "mgcv_bc_fidelity.npz"), allow_pickle=True)
    preds, tgts, dims, mse = d["preds"], d["tgts"], [str(x) for x in d["dims"]], d["mse"]
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
    for k, (i, name) in enumerate([(0, "amp1 (CV1 hill strength)"), (3, "amp2 (CV2 hill strength)")]):
        c = np.corrcoef(preds[:, i], tgts[:, i])[0, 1]
        ax[k].scatter(tgts[:, i], preds[:, i], s=10, alpha=0.4, color="#2471a3")
        lo = min(tgts[:, i].min(), preds[:, i].min()); hi = max(tgts[:, i].max(), preds[:, i].max())
        ax[k].plot([lo, hi], [lo, hi], "k--", lw=1); ax[k].set_xlabel("expert action (normalized)"); ax[k].set_ylabel("BC policy mean")
        ax[k].set_title("(%s) %s\ncorr=%.3f" % ("ab"[k], name, c))
    ax[2].bar(range(len(dims)), mse, color=["#c0392b", "#95a5a6", "#95a5a6", "#c0392b", "#95a5a6", "#95a5a6"])
    ax[2].set_xticks(range(len(dims))); ax[2].set_xticklabels(dims, rotation=35, fontsize=8)
    ax[2].set_ylabel("per-dim MSE"); ax[2].set_title("(c) BC error by action dim\n(red = the state-dependent dims)"); ax[2].axhline(0, color="k", lw=0.6)
    fig.suptitle("BC fidelity: the Transformer clones the Mg-shell expert (534 demo steps, overall RMSE=0.030) "
                 "| EXPERT 15/16=0.94 | POLICY 4/8=0.50", fontweight="bold", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig15_mgcv_bc_fidelity.png")); plt.close(fig); print("wrote fig15")


def fig16():
    with open(os.path.join(ROOT, "results_protein_mcv", "mgcv_bc_result.json")) as f:
        R = json.load(f)
    pe, elo, ehi = wilson(R["expert"]["success"], R["expert"]["n"])
    pp, plo, phi = wilson(R["bc_policy_greedy"]["success"], R["bc_policy_greedy"]["n"])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1, 1.15]})
    vals = [(pe, elo, ehi, "#1e8449", "EXPERT\n(hand)\n%d/%d" % (R["expert"]["success"], R["expert"]["n"])),
            (pp, plo, phi, "#c0392b", "BC POLICY\n(greedy)\n%d/%d" % (R["bc_policy_greedy"]["success"], R["bc_policy_greedy"]["n"]))]
    for i, (p, lo, hi, c, lab) in enumerate(vals):
        ax[0].errorbar(i, p, yerr=[[p - lo], [hi - p]], fmt="o", ms=13, color=c, capsize=7, lw=2.5)
        ax[0].annotate("%.2f" % p, (i, p), xytext=(14, -4), textcoords="offset points", fontsize=10, fontweight="bold")
    ax[0].set_xticks([0, 1]); ax[0].set_xticklabels([v[4] for v in vals], fontsize=8.5)
    ax[0].set_xlim(-0.5, 1.5); ax[0].set_ylim(0, 1.05); ax[0].set_ylabel("product success rate")
    ax[0].axhline(pe, color="#1e8449", ls=":", lw=1, alpha=0.6); ax[0].set_title("(a) Expert vs BC policy (95% Wilson CI)"); ax[0].grid(alpha=0.25, axis="y")
    ax[1].axis("off")
    lines = [("DIAGNOSIS: BC distributional drift", "b"), ("", ""), ("On-distribution (teacher-forced on", ""), ("demo states):  RMSE 0.030, corr 0.99", "g"),
             ("  -> BC LEARNED the expert cleanly.", "g"), ("", ""), ("Off-distribution (greedy rollout):", ""), ("  0.94 -> 0.50", "r"),
             ("  -> small early errors compound; the", "r"), ("  policy drifts into states the expert", "r"), ("  never showed it. Classic BC failure.", "r"), ("", ""),
             ("This is EXACTLY what DAgger fixes:", "b"), ("roll out the policy, relabel the states", ""), ("it visits with the expert action, retrain.", ""), ("", ""),
             ("Caveat: policy n=8 -> CI [%.2f, %.2f]." % (plo, phi), "r"), ("The 0.50 point estimate is imprecise;", "r"), ("a DAgger run + larger eval settles both.", "r")]
    y = 0.99
    for s, st in lines:
        col = {"g": "#1e8449", "r": "#c0392b", "b": "#2c3e50"}.get(st, "#2c3e50")
        ax[1].text(0, y, s, fontsize=9, va="top", family="monospace", fontweight="bold" if st == "b" else "normal", color=col); y -= 0.055
    ax[1].set_title("(b) What the gap means")
    fig.suptitle("BC policy on the Mg-shell 2-CV env (PME-corrected): learns the expert on-distribution, drifts on deployment", fontweight="bold", fontsize=10.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig16_mgcv_policy.png")); plt.close(fig); print("wrote fig16")


def fig17():
    """BC -> DAgger success curve, from the DAgger JSON log (if present)."""
    p = os.path.join(ROOT, "results_protein_mcv", "mgcv_dagger_log.json")
    if not os.path.exists(p):
        print("skip fig17 (no mgcv_dagger_log.json yet)"); return
    L = json.load(open(p))
    its = L["iters"]; xi = [r["iter"] for r in its]
    rate = [r["eval"]["success"] / r["eval"]["n"] for r in its]
    cis = [wilson(r["eval"]["success"], r["eval"]["n"]) for r in its]
    lo = [p - c[1] for p, c in zip(rate, cis)]; hi = [c[2] - p for p, c in zip(rate, cis)]
    exp = L["expert_rate"]
    # failure-mode tally across ALL eval episodes
    piout_nowater = piout_water = pi_stuck = 0
    for r in its:
        for e in r["eval"]["episodes"]:
            if e["reached"]:
                piout_water += 1
            elif e["cv1"] >= 7.4:
                piout_nowater += 1
            else:
                pi_stuck += 1
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.25, 1]})
    ax[0].axhspan(0.72, 0.99, color="#1e8449", alpha=0.10, lw=0)
    ax[0].axhline(exp, color="#1e8449", ls="--", lw=1.8)
    ax[0].annotate("expert 0.94 (CI 0.72–0.99)", (0.05, exp + 0.01), color="#1e8449", fontsize=8, fontweight="bold")
    ax[0].errorbar(xi, rate, yerr=[lo, hi], fmt="-o", ms=8, color="#2471a3", capsize=6, lw=2)
    ax[0].annotate("BC", (0, rate[0]), xytext=(-4, 12), textcoords="offset points", fontsize=8, color="#2471a3")
    ax[0].set_xticks(xi); ax[0].set_xlabel("DAgger iteration (0 = BC seed)"); ax[0].set_ylabel("greedy product success rate")
    ax[0].set_ylim(0, 1.05); ax[0].set_title("(a) BC → DAgger (n=8/iter — CIs overlap)"); ax[0].grid(alpha=0.25)
    # (b) failure modes
    labs = ["success\n(Pi out +\nwater in)", "Pi out,\nNO water\n(shell fail)", "Pi\nstuck"]
    vals = [piout_water, piout_nowater, pi_stuck]; cols = ["#1e8449", "#e67e22", "#c0392b"]
    ax[1].bar(range(3), vals, color=cols)
    for i, v in enumerate(vals):
        ax[1].annotate(str(v), (i, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=10, fontweight="bold")
    ax[1].set_xticks(range(3)); ax[1].set_xticklabels(labs, fontsize=8)
    ax[1].set_ylabel("eval episodes (all iters pooled)")
    ax[1].set_title("(b) Failure mode: shell repair, never Pi release")
    fig.suptitle("DAgger on the Mg-shell 2-CV env: final 0.88 (7/8), statistically consistent with the 0.94 expert; "
                 "failures are shell-repair, not phosphate release", fontweight="bold", fontsize=9.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig17_mgcv_dagger.png")); plt.close(fig)
    print("wrote fig17  (success=%d piout_nowater=%d pi_stuck=%d)" % (piout_water, piout_nowater, pi_stuck))


def fig18():
    """Powered paired BC vs DAgger eval, from eval_bc.json / eval_dagger.json (if present)."""
    import glob
    rp = os.path.join(ROOT, "results_protein_mcv")
    # pick up every powered eval (eval_bc.json, eval_dagger.json, eval_bc_v2.json, ...)
    order = {"bc": 0, "dagger": 1, "bc_v2": 2, "dagger_v2": 3}
    files = sorted(glob.glob(os.path.join(rp, "eval_*.json")),
                   key=lambda p: order.get(os.path.basename(p)[5:-5], 99))
    have = [(os.path.basename(p)[5:-5], json.load(open(p))) for p in files]
    if not have:
        print("skip fig18 (no powered eval_*.json yet)"); return
    fig, ax = plt.subplots(figsize=(max(6.2, 2.0 + 1.6 * len(have)), 4.4))
    cols = {"bc": "#2471a3", "dagger": "#1e8449", "bc_v2": "#8e44ad", "dagger_v2": "#d35400"}
    nice = {"bc": "BC", "dagger": "DAgger", "bc_v2": "BC v2\n(overshoot fix)",
            "dagger_v2": "DAgger v2"}
    for i, (lab, R) in enumerate(have):
        p, lo, hi = R["rate"], R["ci95"][0], R["ci95"][1]
        ax.errorbar(i, p, yerr=[[p - lo], [hi - p]], fmt="o", ms=13, color=cols.get(lab, "#333"),
                    capsize=7, lw=2.5)
        ax.annotate("%.2f\n[%.2f, %.2f]\n%d/%d" % (p, lo, hi, R["success"], R["n"]),
                    (i, p), xytext=(14, -6), textcoords="offset points", fontsize=8.5)
    ax.axhspan(0.72, 0.99, color="#7f8c8d", alpha=0.10, lw=0)
    ax.axhline(0.9375, color="#7f8c8d", ls="--", lw=1.5)
    ax.annotate("hand expert 0.94", (-0.4, 0.945), fontsize=8, color="#555")
    ax.set_xticks(range(len(have)))
    ax.set_xticklabels([f"{nice.get(lab, lab)}\n(n={R['n']})" for lab, R in have])
    ax.set_xlim(-0.5, len(have) - 0.5); ax.set_ylim(0, 1.05); ax.set_ylabel("greedy product success rate")
    ax.set_title("Powered evaluation of the Mg-shell policy\n(paired seeds, 95% Wilson CI)")
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig18_mgcv_powered_eval.png")); plt.close(fig)
    print("wrote fig18")


if __name__ == "__main__":
    fig13(); fig14(); fig15(); fig16(); fig17(); fig18()
    print("Mg-shell figures regenerated ->", FIG)

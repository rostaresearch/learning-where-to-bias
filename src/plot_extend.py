"""
fig19: the matched Ras-1D vs Ras-2D contrast (T1 / Gap 4).

Reads results_protein_mcv/extend_cv1only.json (Mg-P only) and extend_2cv.json (Mg-P +
Mg-shell) and draws CV1 versus time across the biased drive and the bias-off extension,
with a vertical line at bias-off for EACH replicate. The story: after the bias is removed,
the Mg-P-only arm rebounds toward the bound state, while the 2-CV arm (shell repaired)
stays out.

The panel is only meaningful if both arms were released at the SAME CV1 depth (the agreed
12-13 A protocol, see extend_unbiased.py --release-cv1). The legend prints each arm's mean
release depth and the script warns if the arms disagree, because a difference there produces
the same figure for a trivial reason: whatever is parked closer to the basin falls back into
it. Runs written before 2026-08-21 have no "release_cv1" key and were released at 7.4-10.6 A
by the env `done` flag -- they are treated as 8 A here and must not be pooled with new runs.

Usage: PYTHONPATH=src python src/plot_extend.py
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
FIG = os.path.join(ROOT, "figures")
RP = os.path.join(ROOT, "results_protein_mcv")
CV2_COLLAPSE_A, TARGET_CV2_A, TARGET_CN = 1.86, 4.00, 2.80   # env_protein_mgcv
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})


def _load_arm(prefix):
    """All replicate JSONs for an arm: extend_<prefix>.json and extend_<prefix>_*.json."""
    import glob
    out = []
    for p in sorted(glob.glob(os.path.join(RP, f"extend_{prefix}*.json"))):
        try:
            out.append(json.load(open(p)))
        except Exception:
            pass
    return out


def plot_shell(have, pre):
    """fig19b: Edina's ask (2026-08-21) -- the same stability proof as fig19, but for the Mg
    coordination rather than the Mg-P distance. Top panel CV2 = Mg-O3B (does the GDP beta-oxygen
    stay off the Mg, or swing back onto it?), bottom panel the water count CN.

    This is where the 2-CV arm earns its place. fig19 shows CV1 reaching a stable endpoint in
    BOTH arms -- that is why the Gap-4 stability claim died. CV2 does not: without the second
    hill the beta-oxygen collapses onto the vacated site and stays there."""
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.4), sharex=True,
                             gridspec_kw={"height_ratios": [1.35, 1]})
    ax, axc = axes
    for tag, lab, col, runs in have:
        c2f, cnf = [], []
        for R in runs:
            b = np.array(R["biased"]); u = np.array(R["unbiased"])
            t_off = b[-1, 0] if len(b) else 0.0
            alpha = 0.9 if len(runs) == 1 else 0.55
            for a, j in ((ax, 2), (axc, 3)):
                a.plot(b[:, 0], b[:, j], "-", color=col, lw=1.4, alpha=alpha)
                a.plot(t_off + u[:, 0], u[:, j], "--", color=col, lw=1.4, alpha=alpha)
                a.axvline(t_off, color=col, ls=":", lw=0.9, alpha=0.35)
            late = u[:, 0] >= u[-1, 0] - 20.0          # last 20 ps = the settled endpoint
            c2f.append(u[late, 2].mean()); cnf.append(u[late, 3].mean())
        n = len(runs)
        lab_n = f"{lab} (n={n})" if n > 1 else lab
        ax.plot([], [], "-", color=col, lw=2.2,
                label=f"{lab_n}: CV2 endpoint {np.mean(c2f):.1f} A"
                      + (f" +/- {np.std(c2f):.1f}" if n > 1 else ""))
        axc.plot([], [], "-", color=col, lw=2.2,
                 label=f"{lab_n}: CN endpoint {np.mean(cnf):.2f}"
                       + (f" +/- {np.std(cnf):.2f}" if n > 1 else ""))
    ax.axhspan(0, CV2_COLLAPSE_A, color="#c0392b", alpha=0.08, lw=0)
    ax.axhline(CV2_COLLAPSE_A, color="#c0392b", ls="--", lw=1.1)
    ax.annotate(f"O3B collapsed onto the Mg ({CV2_COLLAPSE_A} A)", (1, CV2_COLLAPSE_A + 0.15),
                fontsize=8, color="#a03020")
    ax.axhline(TARGET_CV2_A, color="#7f8c8d", ls=":", lw=1.0)
    ax.annotate(f"CV2 target {TARGET_CV2_A:.0f} A", (1, TARGET_CV2_A + 0.15), fontsize=8, color="#777")
    ax.set_ylabel("CV2 = Mg-O3B (A)")
    ax.set_title("Does the Mg coordination also reach a stable endpoint?  (companion to fig19)",
                 fontsize=9.5)
    ax.legend(fontsize=8, loc="upper left")
    axc.axhline(TARGET_CN, color="#7f8c8d", ls="--", lw=1.1)
    axc.annotate(f"water in ({TARGET_CN})", (1, TARGET_CN + 0.04), fontsize=8, color="#777")
    axc.set_ylabel("CN (waters on Mg)"); axc.set_xlabel("time (ps)")
    axc.legend(fontsize=8, loc="lower left")
    axc.annotate("solid = biased drive, dashed = unbiased extension; dotted vertical = bias OFF",
                 (0.98, 0.04), xycoords="axes fraction", ha="right", fontsize=7.5, color="#555")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig19b_extend_shell.png")); plt.close(fig)
    print("wrote fig19b (Mg coordination endpoint)")


def main():
    # --set picks WHICH family of runs to plot, by tag prefix. The 12.5 A protocol runs are
    # tagged r125_* so they live alongside the pre-2026-08-21 files without the globs below
    # ever pooling the two (extend_cv1only* cannot match extend_r125_cv1only*). Use
    # `--set legacy` to redraw the old 7.4-10.6 A release runs.
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="r125", choices=["r125", "legacy"],
                    help="r125 = the 12.5 A release protocol (default); legacy = the old runs")
    a = ap.parse_args()
    pre = "" if a.set == "legacy" else f"{a.set}_"
    arms = [(f"{pre}cv1only", "Mg-P only (Ras-1D control)", "#c0392b"),
            (f"{pre}2cv", "Mg-P + Mg-shell (Ras-2D)", "#1e8449")]
    have = [(t, lab, c, _load_arm(t)) for (t, lab, c) in arms if _load_arm(t)]
    if not have:
        print(f"skip fig19: no extend_{pre}*.json yet -- run extend_unbiased.py "
              f"--release-cv1 12.5 with --tag {pre}cv1only_s1 etc. first"); return
    fig, ax = plt.subplots(figsize=(9, 4.6))
    releases = []          # every run's actual release depth, for the matching check
    for tag, lab, col, runs in have:
        finals, rel = [], []
        for k, R in enumerate(runs):
            b = np.array(R["biased"]); u = np.array(R["unbiased"])
            t_off = b[-1, 0] if len(b) else 0.0
            alpha = 0.9 if len(runs) == 1 else 0.55
            ax.plot(b[:, 0], b[:, 1], "-", color=col, lw=1.4, alpha=alpha)
            ax.plot(t_off + u[:, 0], u[:, 1], "--", color=col, lw=1.4, alpha=alpha)
            # one bias-off marker PER REPLICATE: the replicates release at different times,
            # and the old single axvline (drawn from the last run's t_off) implied they did
            # not, hiding e.g. a 120 ps release behind a line at 70 ps.
            ax.axvline(t_off, color=col, ls=":", lw=0.9, alpha=0.35)
            finals.append(u[-1, 1]); rel.append(b[-1, 1] if len(b) else float("nan"))
        releases += rel
        n = len(runs)
        lab_n = f"{lab} (n={n})" if n > 1 else lab
        ax.plot([], [], "-", color=col, lw=2.2,
                label=f"{lab_n}: released at {np.mean(rel):.1f} A"
                      + (f" +/- {np.std(rel):.1f}" if n > 1 else "")
                      + f" -> unbiased CV1 {np.mean(finals):.1f} A"
                      + (f" +/- {np.std(finals):.1f}" if n > 1 else ""))
    # Release depth. Legacy runs (before 2026-08-21) have no "release_cv1" key at all: they
    # were released by the env `done` flag at whatever depth it happened to fire, which is a
    # different event in the two arms. Those must be called out, not silently defaulted.
    all_runs = [r for _, _, _, runs in have for r in runs]
    legacy = [r for r in all_runs if "release_cv1" not in r]
    rel_set = sorted({round(float(r["release_cv1"]), 2) for r in all_runs if "release_cv1" in r})
    unmatched = [r for r in all_runs if r.get("released") is False]
    if legacy:
        print(f"WARNING: {len(legacy)}/{len(all_runs)} runs predate the fixed release protocol "
              "(no release_cv1); they stopped on the env done flag at 7.4-10.6 A, which fires at "
              "different depths in the 1D and 2D arms. The contrast is confounded by release "
              "distance -- re-run with extend_unbiased.py --release-cv1 12.5 before publishing.")
    if len(rel_set) > 1:
        print(f"WARNING: runs used different release depths {rel_set} A -- do not pool them.")
    if unmatched:
        print(f"WARNING: {len(unmatched)} run(s) never reached the release depth "
              "(budget exhausted); they are not matched to the rest.")
    banner = ("CONFOUNDED: arms released at different depths"
              if (legacy or len(rel_set) > 1) else None)
    if len(rel_set) == 1:
        rel_line = rel_set[0]
        ax.axhline(rel_line, color="#7f8c8d", ls="--", lw=1.2)
        ax.annotate(f"release depth {rel_line:.1f} A", (1, rel_line + 0.15), fontsize=8, color="#555")
    if not rel_set or abs((rel_set[0] if rel_set else 0.0) - 8.0) > 0.05:
        ax.axhline(8.0, color="#95a5a6", ls=":", lw=1.0)
        ax.annotate("unbound threshold 8 A", (1, 8.15), fontsize=8, color="#777")
    if banner:
        ax.annotate(banner, (0.02, 0.03), xycoords="axes fraction", ha="left",
                    fontsize=8.5, color="#b03a2e", weight="bold")
    span = max(releases) if releases else 13.0
    ax.axhspan(0, 4.0, color="#3498db", alpha=0.08, lw=0)
    ax.annotate("bound basin", (1, 3.2), fontsize=8, color="#2471a3")
    ax.annotate("bias OFF (dotted line);\nsolid = biased drive, dashed = unbiased extension",
                (0.98, 0.03), xycoords="axes fraction", ha="right", fontsize=7.5, color="#555")
    ax.set_xlabel("time (ps)"); ax.set_ylabel("CV1 = Mg-P (A)")
    ax.set_ylim(2, max(13.0, span + 1.0))
    ax.set_title("Matched Ras-1D vs Ras-2D on corrected physics: does the phosphate stay out "
                 "when the bias is removed?", fontsize=9.5)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig19_extend_1d_vs_2d.png")); plt.close(fig)
    print("wrote fig19  (arms: %s)" % ", ".join(t for t, _, _, _ in have))
    plot_shell(have, pre)


if __name__ == "__main__":
    main()

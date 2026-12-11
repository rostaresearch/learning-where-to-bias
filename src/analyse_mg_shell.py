"""
Mg first-shell census: what does the magnesium coordination actually look like after the
phosphate leaves, with one CV versus two?

The extension runs save no coordinates (env_protein._propagate never writes a DCD; its
`dcdfreq` is only a sub-stepping block size). What they DO save, since 2026-08-14, is one
distance per candidate first-shell ligand per frame:

    [ps, Mg-P(Pi), Mg-O3B, waterCN, Mg-Thr35, Mg-O2B, Mg-Ser17]

That turns out to be the whole shell. Counting ligands inside the first-shell cutoff in the
bound state gives 5.96-5.98 across every run -- i.e. the six channels reproduce the known
octahedral Mg2+ coordination exactly, with nothing missing. So we can do a full census from
the JSONs alone, no re-run needed.

Usage:  PYTHONPATH=src python src/analyse_mg_shell.py
        PYTHONPATH=src python src/analyse_mg_shell.py --set legacy
"""
import os, json, glob, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
FIG, RP = os.path.join(ROOT, "figures"), os.path.join(ROOT, "results_protein_mcv")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})

# Mg-O first shell. 2.6 A is the same midpoint the env's water CN switch uses, and it cleanly
# separates coordinated (1.78-2.21 A) from second-shell (>3.2 A) in this system. Pi is tracked
# as Mg-P, one bond further out than the oxygen that actually coordinates, hence its own cutoff.
CUT_O, CUT_P = 2.6, 3.5
# column index, label, colour
LIG = [(6, "Ser17", "#2980b9"), (4, "Thr35", "#8e44ad"), (5, "GDP O2B", "#16a085"),
       (2, "GDP O3B", "#c0392b"), (1, "Pi", "#e67e22")]


def census(arr):
    """Mean occupancy of each ligand + the water CN over the frames given."""
    occ = {lab: float((arr[:, j] < (CUT_P if j == 1 else CUT_O)).mean()) for j, lab, _ in LIG}
    occ["water"] = float(arr[:, 3].mean())
    occ["total"] = float(sum(occ.values()))
    return occ


def load(pre):
    out = {}
    for p in sorted(glob.glob(os.path.join(RP, f"extend_{pre}*.json"))):
        d = json.load(open(p))
        u = np.array(d["unbiased"]); b = np.array(d["biased"])
        if u.shape[1] < 7:            # pre-2026-08-14 runs logged only 4 channels
            print(f"  skip {os.path.basename(p)} (only {u.shape[1]} channels, no shell logging)")
            continue
        out[os.path.basename(p)[7:-5]] = (b, u)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="r125", choices=["r125", "legacy"])
    a = ap.parse_args()
    pre = "" if a.set == "legacy" else f"{a.set}_"
    arms = [(f"{pre}cv1only", "1 CV (Mg-P only)", "#c0392b"),
            (f"{pre}2cv", "2 CV (Mg-P + Mg-shell)", "#1e8449")]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    any_run = False
    for ax, (tag, lab, col) in zip(axes, arms):
        runs = load(tag)
        if not runs:
            continue
        any_run = True
        print(f"\n=== {lab}  (n={len(runs)}) ===")
        print(f"  {'run':16s}{'phase':10s}" + "".join(f"{l:>9}" for _, l, _ in LIG)
              + f"{'water':>9}{'TOTAL':>8}")
        # stack the mean occupancy across replicates, on time-since-release
        n = min(len(u) for _, u in runs.values())
        t = list(runs.values())[0][1][:n, 0]
        stack, ends = [], []
        for j, l, c in LIG:
            m = np.mean([(u[:n, j] < (CUT_P if j == 1 else CUT_O)).astype(float)
                         for _, u in runs.values()], axis=0)
            stack.append((l, c, m))
        stack.append(("water", "#7f8c8d",
                      np.mean([u[:n, 3] for _, u in runs.values()], axis=0)))
        for nm, (b, u) in runs.items():
            st = census(b[:1])
            en = census(u[u[:, 0] >= u[-1, 0] - 20.0])
            ends.append(en)
            for ph, o in (("bound", st), ("endpoint", en)):
                print(f"  {nm if ph=='bound' else '':16s}{ph:10s}"
                      + "".join(f"{o[l]:9.2f}" for _, l, _ in LIG)
                      + f"{o['water']:9.2f}{o['total']:8.2f}")
        mean_tot = np.mean([e["total"] for e in ends])
        print(f"  -> mean endpoint coordination number: {mean_tot:.2f}  (octahedral = 6)")

        base = np.zeros(n)
        for l, c, m in stack:
            ax.fill_between(t, base, base + m, color=c, alpha=0.85, lw=0, label=l)
            base = base + m
        ax.plot(t, base, color="k", lw=1.2)
        ax.axhline(6, color="k", ls="--", lw=1.0)
        ax.set_title(f"{lab}   (n={len(runs)}, endpoint CN {mean_tot:.1f})", fontsize=9.5)
        ax.set_xlabel("time after bias OFF (ps)"); ax.set_ylim(0, 6.8)
    if not any_run:
        print("no runs with shell logging found"); return
    axes[0].set_ylabel("Mg coordination number")
    axes[0].annotate("octahedral (6)", (1, 6.08), fontsize=8)
    axes[1].legend(fontsize=8, loc="lower right", ncol=2, framealpha=0.9)
    fig.suptitle("Mg first-shell composition after the phosphate leaves: 1 CV vs 2 CV",
                 fontsize=10.5, y=1.01)
    fig.tight_layout()
    out = os.path.join(FIG, "fig22_mg_shell_census.png")
    fig.savefig(out); plt.close(fig)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()

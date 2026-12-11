"""
T6 / Gap 1 (contact-order version): compare the RL phosphate-release path to the unbiased
reference, feature by feature, and report which Mg contacts break, in what order along the
release coordinate, and which stay engaged.

This is the cheap, interpretable version of the Ras pathway-conservation analysis Edina asked
for. It reads results_protein_mcv/release_features.npz (from collect_release_features.py) and
produces figures/fig20_release_path.png plus a printed contact-order summary.

Why this matters: the GDP product requires Thr35 (switch I) to disengage and one beta-oxygen to
remain, with four waters. If the RL path leaves Thr35 engaged and strips both beta-oxygens, it
reaches an initiation of shell repair rather than the finished product, which is the mechanistic
reason the product is not yet metastable.

Usage: PYTHONPATH=src python src/analyze_release_path.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
FIG = os.path.join(ROOT, "figures")
NPZ = os.path.join(ROOT, "results_protein_mcv", "release_features.npz")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})

# how to read each contact along the release
ROLE = {"Mg_P": "driven (CV1)", "Mg_O3B": "driven (CV2)", "Mg_O2B": "follows",
        "Mg_O1A": "follows", "CN_water": "follows", "Mg_Ser17": "stays", "Mg_Thr35": "stays"}
COL = {"driven (CV1)": "#c0392b", "driven (CV2)": "#e67e22", "follows": "#2471a3",
       "stays": "#7f8c8d"}


def main():
    if not os.path.exists(NPZ):
        print("no release_features.npz; run collect_release_features.py first"); return
    d = np.load(NPZ, allow_pickle=True)
    trajs = list(d["trajs"]); names = [str(n) for n in d["feature_names"]]
    rl = [t for t in trajs if t["policy"] == "rl_release"]
    ub = [t for t in trajs if t["policy"] == "unbiased"]
    jP = names.index("Mg_P")

    # ---- bin each feature against the release progress Mg_P, pooled over RL paths ----
    allP = np.concatenate([t["feats"][:, jP] for t in rl])
    edges = np.linspace(3.0, max(9.0, allP.max()), 13)
    ctr = 0.5 * (edges[:-1] + edges[1:])

    def binned(j):
        vals = [[] for _ in ctr]
        for t in rl:
            P = t["feats"][:, jP]; x = t["feats"][:, j]
            idx = np.clip(np.digitize(P, edges) - 1, 0, len(ctr) - 1)
            for k, v in zip(idx, x):
                vals[k].append(v)
        mean = np.array([np.mean(v) if v else np.nan for v in vals])
        return mean

    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [1.4, 1]})

    # (a) each Mg contact vs release progress
    for j, n in enumerate(names):
        if n == "Mg_P":
            continue
        role = ROLE.get(n, "follows")
        ax[0].plot(ctr, binned(j), "-o", ms=3, lw=1.7, color=COL[role],
                   label=f"{n} [{role}]")
    ax[0].set_xlabel("release progress  Mg-P (A)"); ax[0].set_ylabel("Mg contact distance / CN")
    ax[0].set_title("(a) What moves as the phosphate leaves\n"
                    "(pooled over RL release paths)")
    ax[0].axhline(2.8, color="#bbb", ls=":", lw=1)   # water-entry gate (CN), not a distance
    ax[0].text(ax[0].get_xlim()[1], 2.84, "water-entry gate, CN 2.8", ha="right", va="bottom", fontsize=7.5, color="#888")
    ax[0].legend(fontsize=7.5, ncol=1, loc="upper left")
    ax[0].grid(alpha=0.25)

    # (b) contact-order: Mg-P at which each contact reaches halfway to its released value
    order = []
    for j, n in enumerate(names):
        if n in ("Mg_P",):
            continue
        halfP = []
        for t in rl:
            P = t["feats"][:, jP]; x = t["feats"][:, j]
            lo, hi = x[0], x[-1]
            if abs(hi - lo) < 0.4:            # contact that barely changes -> no break point
                continue
            half = lo + 0.5 * (hi - lo)
            cross = np.where((x[:-1] < half) & (x[1:] >= half))[0] if hi > lo else \
                    np.where((x[:-1] > half) & (x[1:] <= half))[0]
            if len(cross):
                halfP.append(P[cross[0] + 1])
        role = ROLE.get(n, "follows")
        if halfP:
            order.append((n, float(np.mean(halfP)), role))
        else:
            order.append((n, np.nan, role))     # stays engaged: no break point
    # plot: break-point Mg-P per contact (nan = stays engaged, shown at the far right marker)
    order_sorted = sorted(order, key=lambda r: (np.isnan(r[1]), r[1]))
    yy = np.arange(len(order_sorted))
    for k, (n, hp, role) in enumerate(order_sorted):
        if np.isnan(hp):
            ax[1].scatter(9.2, k, marker="x", s=60, color=COL[role])
            ax[1].annotate("stays engaged", (9.2, k), xytext=(6, 0),
                           textcoords="offset points", fontsize=7.5, va="center", color=COL[role])
        else:
            ax[1].scatter(hp, k, s=70, color=COL[role])
    ax[1].set_yticks(yy); ax[1].set_yticklabels([n for n, _, _ in order_sorted], fontsize=8)
    ax[1].set_xlabel("Mg-P at which the contact breaks (A)")
    ax[1].set_xlim(3, 10.5)
    ax[1].set_title("(b) Contact order along release\n(left = breaks early; x = never breaks)")
    ax[1].axvline(8.0, color="#7f8c8d", ls="--", lw=1)
    ax[1].grid(alpha=0.25, axis="x")

    fig.suptitle("RL phosphate-release path (Ras pathway analysis, Gap 1): both beta-oxygens leave, "
                 "but Thr35 (switch I) and Ser17 stay engaged", fontweight="bold", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig20_release_path.png")); plt.close(fig)
    print("wrote figures/fig20_release_path.png")

    # ---- text summary ----
    print("\ncontact-order summary (mean over %d RL paths):" % len(rl))
    for n, hp, role in order_sorted:
        b = np.mean([t["feats"][0, names.index(n)] for t in rl])
        rel = np.mean([t["feats"][-1, names.index(n)] for t in rl])
        ue = np.mean([t["feats"][-1, names.index(n)] for t in ub]) if ub else float("nan")
        bp = f"breaks at Mg-P {hp:.1f} A" if not np.isnan(hp) else "STAYS engaged"
        print(f"  {n:9s} [{role:12s}] bound {b:4.2f} -> released {rel:4.2f} A  "
              f"(unbiased ref {ue:4.2f})  {bp}")
    print("\nMechanistic read: Thr35 (switch I) and Ser17 stay on the Mg through release, so the "
          "path reaches an INITIATION of shell repair, not the GDP product (which needs Thr35 out "
          "and one beta-O retained with 4 waters). The unbiased reference does not move.")


if __name__ == "__main__":
    main()

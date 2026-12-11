"""
Ras pathway-conservation analysis from BC-policy mechanism trajectories (pathways.npz).

Three measures (no unbiased release reference exists on Ras, so this is within-method
reproducibility + mechanism-consistency, the honest doable version):

  (1) CORRIDOR  — interpolate every episode onto a common progress axis s in [0,1] and
      report the mean +/- std envelope of each coordinate. A thin envelope = the RL bias
      drives release along a reproducible pathway. Headline number: mean across
      coords/progress of the across-episode std (the "pathway spread"), reached episodes.

  (2) ORDERING  — per episode, the progress s at which each mechanism event fires
      (Pi leaves, O3B releases, water enters, Thr35 disengages); report the canonical
      median order and the fraction of episodes consistent with each pairwise ordering.

  (3) SUCCESS vs FAILURE — do failures leave the corridor (overshoot CV1 while CN stalls)?
      cv1_max vs cn_max per episode, split by reached.

Outputs: pathway_results.json, pathway_envelopes.csv, pathway_events.csv (for MATLAB),
and a quick draft PNG.  Run locally after pulling pathways.npz.
"""
import argparse, json, os
import numpy as np

COLS = ["cv1_MgP", "cv2_MgO3B", "cn_water", "d_MgThr35", "d_MgO2B", "d_MgSer17"]
NG = 25  # progress grid points

# event definitions: (name, col, direction, threshold_A)  direction +1 = crossing upward
EVENTS = [
    ("Pi_out",      0, +1, 6.0),   # Mg-P leaves the bound ~3.3 A pocket
    ("O3B_release", 1, +1, 4.5),   # Mg-O3B breaks from ~3.4 A
    ("water_in",    2, +1, 2.6),   # Mg-water CN rises from ~2.0 toward 3
    ("Thr35_off",   3, +1, 4.0),   # Mg-Thr35 OG1 disengages
]


def resample(traj, ng=NG):
    T = traj.shape[0]
    s = np.linspace(0, 1, T)
    sg = np.linspace(0, 1, ng)
    return np.stack([np.interp(sg, s, traj[:, c]) for c in range(traj.shape[1])], axis=1)


def first_cross(traj, col, direction, thr):
    """Progress fraction s in [0,1] at which coord first crosses thr; nan if never."""
    x = traj[:, col]
    hit = np.where((x >= thr) if direction > 0 else (x <= thr))[0]
    if len(hit) == 0:
        return np.nan
    return hit[0] / max(1, traj.shape[0] - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="pathways.npz")
    ap.add_argument("--out-dir", default=".")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    d = np.load(args.npz, allow_pickle=True)
    trajs = list(d["trajs"]); reached = np.asarray(d["reached"], bool)
    n = len(trajs); nr = int(reached.sum())
    print(f"[analyze] {n} episodes, {nr} reached")

    # ---------- (1) corridor ----------
    R = np.stack([resample(t) for t in trajs])                  # (n, NG, 6)
    Rr = R[reached] if nr >= 2 else R
    mean = np.nanmean(Rr, axis=0); std = np.nanstd(Rr, axis=0)   # (NG, 6)
    sg = np.linspace(0, 1, NG)
    # pathway spread = mean across-episode std over progress, per coord + overall (reached)
    spread_per_coord = {COLS[c]: float(np.nanmean(std[:, c])) for c in range(6)}
    overall_spread = float(np.nanmean(std[:, :4]))              # mechanism coords only

    # ---------- (2) ordering ----------
    ev_s = {name: [] for name, *_ in EVENTS}
    for t in trajs:
        for name, col, dr, thr in EVENTS:
            ev_s[name].append(first_cross(t, col, dr, thr))
    ev_s = {k: np.asarray(v) for k, v in ev_s.items()}
    # reached-only medians + fire fraction
    med = {}
    for name in ev_s:
        v = ev_s[name][reached] if nr >= 1 else ev_s[name]
        med[name] = {"median_s": float(np.nanmedian(v)),
                     "fired_frac": float(np.mean(~np.isnan(ev_s[name])))}
    order = sorted([k for k in med if not np.isnan(med[k]["median_s"])],
                   key=lambda k: med[k]["median_s"])
    # pairwise ordering consistency across reached episodes
    pair = {}
    names = [e[0] for e in EVENTS]
    for i in range(len(names)):
        for j in range(len(names)):
            if i == j:
                continue
            a, b = names[i], names[j]
            va, vb = ev_s[a][reached], ev_s[b][reached]
            ok = ~np.isnan(va) & ~np.isnan(vb)
            if ok.sum() == 0:
                continue
            pair[f"{a}<{b}"] = float(np.mean(va[ok] < vb[ok]))

    # ---------- (3) success vs failure ----------
    cv1_max = np.array([np.nanmax(t[:, 0]) for t in trajs])
    cn_max = np.array([np.nanmax(t[:, 2]) for t in trajs])
    sf = {"reached": {"cv1_max_mean": float(cv1_max[reached].mean()) if nr else None,
                      "cn_max_mean": float(cn_max[reached].mean()) if nr else None},
          "failed":  {"cv1_max_mean": float(cv1_max[~reached].mean()) if (n - nr) else None,
                      "cn_max_mean": float(cn_max[~reached].mean()) if (n - nr) else None}}

    results = {"n": n, "n_reached": nr, "columns": COLS,
               "corridor": {"overall_spread_A": overall_spread, "per_coord_std_A": spread_per_coord},
               "ordering": {"canonical_order": order, "event_medians": med, "pairwise_consistency": pair},
               "success_vs_failure": sf}
    json.dump(results, open(os.path.join(args.out_dir, "pathway_results.json"), "w"), indent=2)

    # envelopes CSV (for MATLAB): s, then mean_c/std_c per coord
    hdr = ["s"] + sum([[f"mean_{c}", f"std_{c}"] for c in COLS], [])
    rows = [[sg[k]] + sum([[mean[k, c], std[k, c]] for c in range(6)], []) for k in range(NG)]
    np.savetxt(os.path.join(args.out_dir, "pathway_envelopes.csv"),
               np.array(rows), delimiter=",", header=",".join(hdr), comments="")
    # events CSV: one row per episode, firing s per event + reached + cv1_max + cn_max
    enames = [e[0] for e in EVENTS]
    ehdr = ["episode", "reached"] + enames + ["cv1_max", "cn_max"]
    erows = [[i, int(reached[i])] + [ev_s[nm][i] for nm in enames] + [cv1_max[i], cn_max[i]]
             for i in range(n)]
    np.savetxt(os.path.join(args.out_dir, "pathway_events.csv"),
               np.array(erows), delimiter=",", header=",".join(ehdr), comments="")

    # ---------- draft figure ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
        # corridor of cv1, cv2, cn vs progress
        for c, lab in [(0, "Mg-P (CV1)"), (1, "Mg-O3B (CV2)"), (2, "water CN")]:
            ax[0].plot(sg, mean[:, c], label=lab)
            ax[0].fill_between(sg, mean[:, c] - std[:, c], mean[:, c] + std[:, c], alpha=0.2)
        ax[0].set_xlabel("progress s"); ax[0].set_ylabel("coordinate (A / count)")
        ax[0].set_title(f"(1) corridor (n_reached={nr})"); ax[0].legend(fontsize=8)
        # ordering: firing-s distributions
        for k, nm in enumerate(enames):
            v = ev_s[nm][reached]; v = v[~np.isnan(v)]
            if len(v): ax[1].scatter(v, np.full_like(v, k) + np.random.default_rng(k).normal(0, .04, len(v)), s=18)
        ax[1].set_yticks(range(len(enames))); ax[1].set_yticklabels(enames, fontsize=8)
        ax[1].set_xlabel("progress s at event"); ax[1].set_title("(2) event ordering")
        # success vs fail
        ax[2].scatter(cv1_max[reached], cn_max[reached], c="tab:green", label="reached", s=30)
        ax[2].scatter(cv1_max[~reached], cn_max[~reached], c="tab:red", label="failed", s=30)
        ax[2].set_xlabel("cv1_max Mg-P (A)"); ax[2].set_ylabel("cn_max"); ax[2].axhline(2.8, ls="--", c="gray")
        ax[2].set_title("(3) success vs failure"); ax[2].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(args.out_dir, "pathway_draft.png"), dpi=130)
        print("[analyze] wrote pathway_draft.png")
    except Exception as e:
        print("[analyze] figure skipped:", e)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

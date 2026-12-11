"""Sensitivity sweeps for the LJ pathway audit — direct LJ analogues of
Clarice's sensitivity_alpha_sweep.py + sensitivity_grid_feature_sweep.py.

§7a (alpha sweep):
  Re-run the canonical audit at alpha ∈ {1e-4, 1e-3, 1e-2} and confirm
  Omega_J / D_edge don't drift across three orders of magnitude.

§7b (grid sweep):
  Re-run with (n_cv, n_feat) ∈ {(8,5), (10,6), (12,8)} — confirms the
  canonical (10, 6) is not cherry-picked.

Reads lj_trajs.npz; writes lj_sensitivity.json.
"""
import argparse, json
import numpy as np

from audit_lj import (build_counts_2d, compute_omega_J_D_edge,
                      bootstrap_audit, _connected_via)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trajs", default="lj_trajs.npz")
    ap.add_argument("--out",   default="lj_sensitivity.json")
    ap.add_argument("--n-boot", type=int, default=100)
    args = ap.parse_args()

    npz = np.load(args.trajs, allow_pickle=True)
    trajs = list(npz["trajs"])
    # Use BC + hand only (the two productive policies)
    trajs = [t for t in trajs if t["policy"] in ("hand", "bc")]

    # Helper to run one (alpha, n_cv, n_feat) cell on one policy
    def one_cell(policy, n_cv, n_feat, alpha):
        ts = [t for t in trajs if t["policy"] == policy]
        msm, grid = build_counts_2d(ts, n_cv=n_cv, n_feat=n_feat)
        data = msm[policy]
        state_cv = grid["state_cv"]
        cv_all = np.concatenate([t["cv"] for t in ts])
        A_cv_max = float(np.quantile(cv_all, 0.70))
        B_cv_min = float(np.quantile(cv_all, 0.30))
        A_set = [int(i) for i, c in enumerate(state_cv) if c >= A_cv_max]
        B_set = [int(i) for i, c in enumerate(state_cv) if c <= B_cv_min]
        # bootstrap CIs
        boot = bootstrap_audit(data["C_all"], data["V_state"], A_set, B_set,
                                n_cv=n_cv, n_feat=n_feat,
                                n_boot=args.n_boot, seed=42,
                                alpha_pseudo=alpha)
        out = {}
        for k in ("Omega_J", "D_edge"):
            v = boot[k]
            out[k] = {"median": float(np.median(v)) if len(v) else float("nan"),
                       "ci90":   [float(np.quantile(v, 0.05)) if len(v) else float("nan"),
                                  float(np.quantile(v, 0.95)) if len(v) else float("nan")]}
        out["n_visited"]  = int((data["C_all"].sum(axis=1) + data["C_all"].sum(axis=0) > 0).sum())
        out["connected"]  = bool(_connected_via(data["C_all"], A_set, B_set))
        return out

    results = {"alpha": {"hand": {}, "bc": {}},
               "grid":  {"hand": {}, "bc": {}}}

    # ----- §7a: alpha sweep at canonical grid (10, 6) -----
    print("=== §7a: alpha sweep ===")
    canonical_grid = (10, 6)
    for alpha in (1e-4, 1e-3, 1e-2):
        for pol in ("hand", "bc"):
            r = one_cell(pol, canonical_grid[0], canonical_grid[1], alpha)
            results["alpha"][pol][f"{alpha:.0e}"] = r
            print(f"  alpha={alpha:.0e}  {pol}: "
                  f"Omega_J={r['Omega_J']['median']:.3f}  "
                  f"D_edge={r['D_edge']['median']:.3f}")

    # ----- §7b: grid sweep at canonical alpha (1e-3) -----
    print("\n=== §7b: grid sweep ===")
    for (nc, nf) in [(8, 5), (10, 6), (12, 8)]:
        for pol in ("hand", "bc"):
            r = one_cell(pol, nc, nf, 1e-3)
            results["grid"][pol][f"{nc}x{nf}"] = r
            print(f"  grid={nc}x{nf}  {pol}: "
                  f"Omega_J={r['Omega_J']['median']:.3f}  "
                  f"D_edge={r['D_edge']['median']:.3f}")

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()

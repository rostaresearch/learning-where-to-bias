"""
Merge per-method 2-D analytical sweep outputs into one combined figure + table.

The sweep is run as one background process per architecture (each into its own
--out-dir writing aggregate.json).  This script concatenates their per-run
records and re-aggregates so the learning-curve PNG and summary_table.csv show
all methods together.

Run:
  PYTHONPATH=src python src/merge_analytical_2d.py \
      --in results_analytical_2d_mlp results_analytical_2d_tf_v1 results_analytical_2d_tf_v2 \
      --out results_analytical_2d
"""
import os, json, csv, argparse
from sweep_analytical_2d import aggregate, plot_curves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inputs", nargs="+", required=True,
                    help="per-method out-dirs, each containing aggregate.json")
    ap.add_argument("--out", default="results_analytical_2d")
    args = ap.parse_args()

    all_runs = []
    n_iters = 0
    for d in args.inputs:
        with open(os.path.join(d, "aggregate.json")) as f:
            j = json.load(f)
        for r in j["runs"]:
            all_runs.append(r)
            n_iters = max(n_iters, max(c["iter"] for c in r["curve"]))
    methods = []
    for r in all_runs:
        if r["method"] not in methods:
            methods.append(r["method"])
    # stable order: mlp, tf_v1, tf_v2 if present
    order = ["mlp", "tf_v1", "tf_v2"]
    methods = [m for m in order if m in methods] + [m for m in methods if m not in order]

    os.makedirs(args.out, exist_ok=True)
    agg = aggregate(all_runs, methods, n_iters)

    with open(os.path.join(args.out, "aggregate.json"), "w") as f:
        json.dump({"methods": methods, "n_iters": n_iters,
                   "runs": all_runs, "aggregate": agg}, f, indent=2)

    with open(os.path.join(args.out, "summary_table.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "n_params", "n_seeds",
                    "BC_only_success_mean", "BC_only_success_se",
                    "final_success_mean", "final_success_se",
                    "final_d_mean", "final_d_se",
                    "eps_to_first_mean", "eps_to_first_se",
                    "n_seeds_ever_succeeded", "wall_s_median"])
        for m in methods:
            a = agg[m]; bc = a["curve"][0]
            w.writerow([m, a["n_params"], a["n_seeds"],
                        f"{bc['success_mean']:.4f}", f"{bc['success_se']:.4f}",
                        f"{a['final_success_mean']:.4f}", f"{a['final_success_se']:.4f}",
                        f"{a['final_d_mean']:.4f}", f"{a['final_d_se']:.4f}",
                        f"{a['eps_to_first_mean']:.1f}", f"{a['eps_to_first_se']:.1f}",
                        a["n_seeds_ever_succeeded"], f"{a['wall_s_median']:.1f}"])

    plot_curves(agg, methods, n_iters,
                os.path.join(args.out, "learning_curves.png"))

    print("\n=== COMBINED SUMMARY (mean +/- SE across seeds) ===")
    print(f"{'method':7s} {'params':>7s} {'seeds':>5s} {'BC-only':>14s} "
          f"{'BC+DAgger':>14s} {'final_d':>14s} {'eps->1st':>10s} {'wall_med':>9s}")
    for m in methods:
        a = agg[m]; bc = a["curve"][0]
        print(f"{m:7s} {a['n_params']:>7d} {a['n_seeds']:>5d} "
              f"{bc['success_mean']:.2f}+/-{bc['success_se']:.2f}   "
              f"{a['final_success_mean']:.2f}+/-{a['final_success_se']:.2f}   "
              f"{a['final_d_mean']:.3f}+/-{a['final_d_se']:.3f}   "
              f"{a['eps_to_first_mean']:>8.0f}  {a['wall_s_median']:>7.0f}s")
    print(f"\nWrote {args.out}/aggregate.json, summary_table.csv, learning_curves.png")


if __name__ == "__main__":
    main()

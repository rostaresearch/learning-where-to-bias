"""
Fig 3 — 2-D analytical method comparison, multi-seed.

Runs the SAME BC + DAgger pipeline used everywhere else in the project on the
2-D analytical surface (env_gaussian_2d.Env2D), for several policy
architectures, across N seeds, and aggregates:

  * learning curves        — greedy eval success vs DAgger iter (mean +/- SE)
  * final success rate     — mean +/- SE across seeds
  * final-CV accuracy      — mean +/- SE of final distance-to-target
  * sample efficiency      — episodes consumed to first successful greedy eval
  * wall-time per seed      — median seconds

Methods compared (each = one architecture, same BC+DAgger recipe):
  mlp    — Markovian MLP baseline (sees only the current state)
  tf_v1  — TransformerAgent   (summed s+a+r token, post-LN)
  tf_v2  — TransformerAgentV2 (per-modality tokens, pre-LN, state-dep std)

iter 0 of every run is BC-only (no DAgger yet), so the same logs also give the
BC vs BC+DAgger ablation for free (iter 0 vs final iter).

Outputs (under --out-dir, default results_analytical_2d/):
  runs/<method>_seed<k>.csv      per-run learning curve
  aggregate.json                 all curves + summary stats
  summary_table.csv              paper-ready per-method summary
  learning_curves.png            mean +/- SE success vs iter

Run:
  PYTHONPATH=src python src/sweep_analytical_2d.py --seeds 10 \
      --iters 8 --seed-demos 80 --episodes-per-iter 20 --eval-episodes 40
"""
import os, json, csv, time, argparse
import numpy as np
import torch

from env_gaussian_2d import (Env2D, ACTION_DIM, STATE_DIM,
                             MAX_ACTIONS_PER_EPISODE)
from agents import MLPAgent, TransformerAgent, TransformerAgentV2
from train import collect_demos, bc_pretrain
from train_dagger import rollout_and_relabel, evaluate

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

METHODS = {
    "mlp":   lambda: MLPAgent(STATE_DIM, ACTION_DIM),
    "tf_v1": lambda: TransformerAgent(STATE_DIM, ACTION_DIM,
                                      max_seq_len=MAX_ACTIONS_PER_EPISODE + 1),
    "tf_v2": lambda: TransformerAgentV2(STATE_DIM, ACTION_DIM,
                                        max_seq_len=MAX_ACTIONS_PER_EPISODE + 1),
}


def run_one(method, seed, args):
    """One BC+DAgger run. Returns dict with the per-iter learning curve."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    env = Env2D(rng=np.random.default_rng(seed))
    agent = METHODS[method]().to(DEVICE)
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)

    t0 = time.time()
    # --- seed dataset: hand-policy demos + BC ---
    demos = collect_demos(env, n_episodes=args.seed_demos,
                          rng=np.random.default_rng(seed + 999),
                          jitter_amp=0.8, jitter_sigma=0.08, jitter_offset=0.08)
    bc_pretrain(agent, demos, optimizer, epochs=args.seed_bc_epochs)
    with torch.no_grad():
        agent.log_std.fill_(-1.5)

    curve = []
    # cumulative environment episodes consumed for demonstrations/rollouts
    cum_eps = args.seed_demos
    e0 = evaluate(env, agent, n_episodes=args.eval_episodes, greedy=True)
    curve.append({"iter": 0, "cum_episodes": cum_eps,
                  "n_demos": sum(d["T"] for d in demos), **e0})

    for it in range(1, args.iters + 1):
        new_demos = []
        n_reached = 0
        for _ in range(args.episodes_per_iter):
            d = rollout_and_relabel(env, agent, MAX_ACTIONS_PER_EPISODE,
                                    action_jitter_std=args.action_jitter)
            n_reached += int(d["reached"])
            new_demos.append(d)
        demos.extend(new_demos)
        cum_eps += args.episodes_per_iter
        bc_pretrain(agent, demos, optimizer, epochs=args.retrain_epochs)
        e = evaluate(env, agent, n_episodes=args.eval_episodes, greedy=True)
        curve.append({"iter": it, "cum_episodes": cum_eps,
                      "n_demos": sum(d["T"] for d in demos),
                      "rollout_success": n_reached / args.episodes_per_iter, **e})

    wall_s = time.time() - t0
    # sample efficiency: first iter with a non-zero greedy eval success rate
    first_hit = next((c for c in curve if c["success_rate"] > 0.0), None)
    eps_to_first = first_hit["cum_episodes"] if first_hit else None
    return {
        "method": method, "seed": seed, "wall_s": wall_s,
        "curve": curve,
        "final_success": curve[-1]["success_rate"],
        "final_d": curve[-1]["mean_final_d"],
        "eps_to_first_success": eps_to_first,
        "n_params": sum(p.numel() for p in agent.parameters()),
    }


def _mean_se(x):
    x = np.asarray([v for v in x if v is not None], dtype=float)
    if len(x) == 0:
        return float("nan"), float("nan")
    se = float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0
    return float(np.mean(x)), se


def aggregate(all_runs, methods, n_iters):
    """Per (method, iter) mean+/-SE success + per-method summary."""
    agg = {}
    for m in methods:
        runs = [r for r in all_runs if r["method"] == m]
        curves = {}
        for it in range(n_iters + 1):
            succ = [next(c["success_rate"] for c in r["curve"] if c["iter"] == it)
                    for r in runs]
            fd = [next(c["mean_final_d"] for c in r["curve"] if c["iter"] == it)
                  for r in runs]
            s_m, s_se = _mean_se(succ)
            d_m, d_se = _mean_se(fd)
            curves[it] = {"success_mean": s_m, "success_se": s_se,
                          "final_d_mean": d_m, "final_d_se": d_se}
        fs_m, fs_se = _mean_se([r["final_success"] for r in runs])
        fd_m, fd_se = _mean_se([r["final_d"] for r in runs])
        eff_m, eff_se = _mean_se([r["eps_to_first_success"] for r in runs])
        n_hit = sum(1 for r in runs if r["eps_to_first_success"] is not None)
        agg[m] = {
            "n_seeds": len(runs),
            "curve": curves,
            "final_success_mean": fs_m, "final_success_se": fs_se,
            "final_d_mean": fd_m, "final_d_se": fd_se,
            "eps_to_first_mean": eff_m, "eps_to_first_se": eff_se,
            "n_seeds_ever_succeeded": n_hit,
            "wall_s_median": float(np.median([r["wall_s"] for r in runs])),
            "n_params": runs[0]["n_params"] if runs else None,
        }
    return agg


def plot_curves(agg, methods, n_iters, out_png):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as ex:  # pragma: no cover
        print(f"[plot] matplotlib unavailable ({ex}); skipping PNG")
        return
    colors = {"mlp": "#c44e52", "tf_v1": "#4c72b0", "tf_v2": "#55a868"}
    labels = {"mlp": "MLP (Markovian)", "tf_v1": "Transformer v1",
              "tf_v2": "Transformer v2"}
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    its = np.arange(n_iters + 1)
    for m in methods:
        c = agg[m]["curve"]
        mean = np.array([c[i]["success_mean"] for i in its])
        se = np.array([c[i]["success_se"] for i in its])
        col = colors.get(m, None)
        ax.plot(its, mean, "-o", ms=4, lw=2, color=col, label=labels.get(m, m))
        ax.fill_between(its, mean - se, mean + se, alpha=0.2, color=col)
    ax.set_xlabel("DAgger iteration  (0 = BC only)")
    ax.set_ylabel("greedy eval success rate")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(f"2-D analytical: method comparison "
                 f"({agg[methods[0]]['n_seeds']} seeds, mean $\\pm$ SE)")
    ax.legend(loc="lower right", frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    print(f"[plot] wrote {out_png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--methods", nargs="+", default=list(METHODS.keys()),
                    choices=list(METHODS.keys()))
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--seed-demos", type=int, default=80)
    ap.add_argument("--seed-bc-epochs", type=int, default=80)
    ap.add_argument("--episodes-per-iter", type=int, default=20)
    ap.add_argument("--retrain-epochs", type=int, default=15)
    ap.add_argument("--eval-episodes", type=int, default=40)
    ap.add_argument("--action-jitter", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out-dir", default="results_analytical_2d")
    args = ap.parse_args()

    os.makedirs(os.path.join(args.out_dir, "runs"), exist_ok=True)
    with open(os.path.join(args.out_dir, "sweep_args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    print(f"2-D analytical sweep  device={DEVICE}  methods={args.methods}  "
          f"seeds={args.seeds}  iters={args.iters}")

    seeds = [args.seed_start + i for i in range(args.seeds)]
    all_runs = []
    t_all = time.time()
    for m in args.methods:
        for s in seeds:
            print(f"\n=== method={m}  seed={s} ===")
            r = run_one(m, s, args)
            all_runs.append(r)
            # per-run csv
            with open(os.path.join(args.out_dir, "runs", f"{m}_seed{s}.csv"),
                      "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(r["curve"][0].keys()),
                                   extrasaction="ignore")
                w.writeheader(); w.writerows(r["curve"])
            print(f"  -> final_success={r['final_success']:.3f}  "
                  f"final_d={r['final_d']:.3f}  "
                  f"eps_to_first={r['eps_to_first_success']}  "
                  f"wall={r['wall_s']:.0f}s  "
                  f"(total elapsed {time.time()-t_all:.0f}s)")

    agg = aggregate(all_runs, args.methods, args.iters)

    # aggregate.json (full)
    with open(os.path.join(args.out_dir, "aggregate.json"), "w") as f:
        json.dump({"args": vars(args), "seeds": seeds,
                   "runs": [{k: v for k, v in r.items() if k != "curve"} |
                            {"curve": r["curve"]} for r in all_runs],
                   "aggregate": agg}, f, indent=2)

    # summary_table.csv (paper-ready)
    with open(os.path.join(args.out_dir, "summary_table.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "n_params", "n_seeds",
                    "BC_only_success_mean", "BC_only_success_se",
                    "final_success_mean", "final_success_se",
                    "final_d_mean", "final_d_se",
                    "eps_to_first_mean", "eps_to_first_se",
                    "n_seeds_ever_succeeded", "wall_s_median"])
        for m in args.methods:
            a = agg[m]
            bc = a["curve"][0]
            w.writerow([m, a["n_params"], a["n_seeds"],
                        f"{bc['success_mean']:.4f}", f"{bc['success_se']:.4f}",
                        f"{a['final_success_mean']:.4f}", f"{a['final_success_se']:.4f}",
                        f"{a['final_d_mean']:.4f}", f"{a['final_d_se']:.4f}",
                        f"{a['eps_to_first_mean']:.1f}", f"{a['eps_to_first_se']:.1f}",
                        a["n_seeds_ever_succeeded"], f"{a['wall_s_median']:.1f}"])

    plot_curves(agg, args.methods, args.iters,
                os.path.join(args.out_dir, "learning_curves.png"))

    # console summary
    print("\n=== SUMMARY (mean +/- SE across seeds) ===")
    print(f"{'method':7s} {'params':>7s} {'BC-only':>14s} {'BC+DAgger':>14s} "
          f"{'final_d':>12s} {'eps->1st':>10s} {'wall_med':>9s}")
    for m in args.methods:
        a = agg[m]; bc = a["curve"][0]
        print(f"{m:7s} {a['n_params']:>7d} "
              f"{bc['success_mean']:.2f}+/-{bc['success_se']:.2f}   "
              f"{a['final_success_mean']:.2f}+/-{a['final_success_se']:.2f}   "
              f"{a['final_d_mean']:.3f}+/-{a['final_d_se']:.3f}  "
              f"{a['eps_to_first_mean']:>8.0f}  {a['wall_s_median']:>7.0f}s")
    print(f"\nDone. Wrote {args.out_dir}/  (total {time.time()-t_all:.0f}s)")


if __name__ == "__main__":
    main()
